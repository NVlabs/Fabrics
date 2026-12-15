# Copyright (c) 2022 NVIDIA CORPORATION.  All rights reserved.
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

""" Kinematics tooling including efficient kernels.
"""

import os
from copy import copy
from math import prod

import numpy as np
import torch
import warp as wp

from fabrics_sim.prod.cuda_stream_utils import setup_torch_to_use_warp_streams
from fabrics_sim.prod.import_urdf import parse_urdf_annotated as parse_urdf
from fabrics_sim.prod.import_usd import parse_usd_annotated as parse_usd
from fabrics_sim.utils.warp_compat import (
    JOINT_FIXED,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
    WP_JOINT_FIXED,
    WP_JOINT_PRISMATIC,
    WP_JOINT_REVOLUTE,
    ModelBuilder,
    warp_to_torch,
)


def extract_link_index_path(link_index, joint_parents):
    """ Extracts the specified link's path from the root to the given link.

    Note: Each link has a joint connecting it to its parent link. The joint_parents array is
    therefore indexed by the link indices.
    """
    path = [link_index]

    # Collect up the link indices in the path from the link_index to the root.
    while True:
        if link_index == 0:
            # We're at the root.
            break

        parent_index = joint_parents[link_index]
        path.append(parent_index)

        link_index = parent_index

    # Then reverse the path so it's from the root to the link index.
    path.reverse()
    return path


def extract_link_paths(joint_parents):
    """ Extracts the link index paths to a given link for each link.

    joint_parents is an array of parent link indices for each link (indices correspond to link
    indices). Runs an O(n^2) algorithm for retrieving the paths. These kinematic trees are small, so
    while algorithmically inefficient, it's still very fast.
    """
    paths = []
    num_links = len(joint_parents)
    for link_index in range(num_links):
        path = extract_link_index_path(link_index, joint_parents)
        paths.append(path)

    return paths


def make_ancestory_matrix_from_paths(link_paths_numpy, device):
    """ Create a link ancestory matrix

    The matrix contains 0 and 1. Let (i,j) be the (row,col) indices. An entry of 1 means link i is
    an ancestor of link j.
    """
    num_links = len(link_paths_numpy)
    link_ancestory_matrix = wp.zeros(shape=(num_links, num_links), dtype=int, device=device)
    link_ancestory_matrix_torch = wp.torch.to_torch(link_ancestory_matrix)

    # We'll look at the link paths to a given link. If a link i appears along the link path of a
    # given link j, then i s an ancessor of j as long as i != j. That last condition only holds for
    # the last index of the path, so we just skip it.
    for j in range(num_links):
        link_path = link_paths_numpy[j]
        for i in link_path[:-1]:
            link_ancestory_matrix_torch[i,j] = 1 

    return link_ancestory_matrix


def paths_to_warp(paths, device):
    """ Convert the list of paths into a warp array.

    The warp array with be num_links x max_path_length+1. The ith link's path will be packed into
    the left-most portion of the ith row. The first element of the row is the length of the paths,
    followed by the link indices along the path.
    """
    num_links = len(paths)
    max_len = max([len(p) for p in paths])
    torch_paths = torch.zeros(num_links, max_len+1, dtype=torch.int32, device=device)
    for link_index in range(num_links):
        path = paths[link_index]
        torch_paths[link_index, 0] = len(path)
        for path_index in range(len(path)):
            torch_paths[link_index, path_index+1] = path[path_index]

    return wp.torch.from_torch(torch_paths)


""" Efficient kernels for computing the forward kinematics of the robot.

The kinematics data for the robot is stored only once and broadcast to each thread. See discussion here:

    https://www.quora.com/In-CUDA-can-you-read-a-memory-address-in-global-memory-at-the-same-time-for-different-threads

In CPU code it's dangerous to have separate threads read from the same memory location, so
everything needs to be copied once per thread. But on GPUs it's not only possible to read from the
same memory location, it's also faster. The hardware pulls the data only once from main memory, then
both has it in cache and very quickly broadcasts it to each thread in a given warp. 

Interpreting the kinematics data:

Each joint is a connection between a parent link and a child link. The parent link, joint, and child
link all have their own local coordinate system. (The joint frame is effective equivalent to the
child frame, but at zero rotation. The child frame accounts for the rotation.)

Transform naming shorthand X_<b><a> denotes a transform from <a> coords to <b> coords.  Think of it
as going from right to left z = X_<b><a> y transforms y from coordinates <a> to z in coordinates
<b>. In newer kernels, we use a more explicit notation X_<a>2<b> which should be read semantically as
transforming from <a> coordinates to <b> coordinates.

In this case, we have labels:
- w: world coords
- j: joint coords
- p: parent link coords
- c: child link coords

(Again, newer kernels will more explicitly write out the names, such as X_child2world (which would
be the child link's frame in world coordinates).)

For example, X_pj will transform from joint coordintes to parent coordinates. The final transform we
want is X_wc, the child link in world coordinates. We calculate it using

  X_wc = X_wp * X_pj * X_jc

Read from right to left, these transforms incrementally transform from child coordinates to joint
coordinates, then from joint coordinates to parent coordinates, then finally from parent coordinates
to world coordinates.

X_jc is defined by the rotation around the joint and is calculated here. X_pj is given from the
data. And X_wp is the previously calculated forward kinematics transform of the parent link.

Question: Don't we also need a transform from from the child coordinates to where the joint lines up
with the link? DH makes this easy, but that also defines the axis, which we're assuming is passed in
here.

Answer: https://urdfpy.readthedocs.io/en/latest/generated/urdfpy.Joint.html#urdfpy.Joint
"joint.origin – The pose of the child link with respect to the parent link’s frame. The joint frame
is defined to be coincident with the child link’s frame, so this is also the pose of the joint frame
with respect to the parent link’s frame."

This is at zero joint angle. Then the joint value makes this shift.
"""

@wp.kernel
def link_transforms_kernel(
        # inputs
        cspace_q: wp.array(dtype=float, ndim=2),
        num_links: wp.int32,
        joint_types: wp.array(dtype=int, ndim=1),
        joint_parents: wp.array(dtype=int, ndim=1),
        joint_transforms_in_parent_coords: wp.array(dtype=wp.transform, ndim=1),
        joint_transforms_in_child_coords: wp.array(dtype=wp.transform, ndim=1),
        local_joint_axes: wp.array(dtype=wp.vec3, ndim=1),
        link2cspace: wp.array(dtype=int, ndim=1),
        # outputs
        link_transforms: wp.array(dtype=wp.transform, ndim=2)):
    """ Calculates the forward kinematic link transforms for each link. This kernel processes the
    entire robot in a single thread, looping through the links.
    """
    tid = wp.tid()

    for link_index in range(num_links):
        parent_index = joint_parents[link_index]
        X_wp = wp.transform_identity()
        if parent_index >= 0:
            X_wp = link_transforms[tid, parent_index]

        joint_axis = local_joint_axes[link_index]
        X_pj = joint_transforms_in_parent_coords[link_index]
        X_cj = joint_transforms_in_child_coords[link_index]
        
        joint_type = joint_types[link_index]
        if joint_type == WP_JOINT_REVOLUTE:
            cspace_index = link2cspace[link_index]
            q = cspace_q[tid, cspace_index]
            X_jc = wp.transform(wp.vec3(), wp.quat_from_axis_angle(joint_axis, q))
        elif joint_type == WP_JOINT_PRISMATIC:
            cspace_index = link2cspace[link_index]
            q = cspace_q[tid, cspace_index]
            X_jc = wp.transform(joint_axis * q, wp.quat_identity())
        elif joint_type == WP_JOINT_FIXED:
            X_jc = wp.transform_identity()

        X_wc = X_wp * X_pj * X_jc * wp.transform_inverse(X_cj)
        link_transforms[tid, link_index] = X_wc


@wp.kernel
def link_transforms_multithreaded_kernel(
        # inputs
        cspace_q: wp.array(dtype=float, ndim=2),
        joint_types: wp.array(dtype=int, ndim=1),
        joint_parents: wp.array(dtype=int, ndim=1),
        joint_transforms_in_parent_coords: wp.array(dtype=wp.transform, ndim=1),
        joint_transforms_in_child_coords: wp.array(dtype=wp.transform, ndim=1),
        local_joint_axes: wp.array(dtype=wp.vec3, ndim=1),
        link_paths: wp.array(dtype=int, ndim=2),
        link2cspace: wp.array(dtype=int, ndim=1),
        # outputs
        link_transforms: wp.array(dtype=wp.transform, ndim=2)):
    """ This version of the kernel computes each link transform in a separate thread rather than all
    of them in a sequential loop.
    """
    batch_index, target_link_index = wp.tid()

    X_wc = wp.transform_identity()

    path_length = link_paths[target_link_index, 0]
    for i in range(path_length):
        link_index = link_paths[target_link_index, i+1]
        joint_axis = local_joint_axes[link_index]
        X_pj = joint_transforms_in_parent_coords[link_index]
        X_cj = joint_transforms_in_child_coords[link_index]
        
        joint_type = joint_types[link_index]
        if joint_type == WP_JOINT_REVOLUTE:
            cspace_index = link2cspace[link_index]
            q = cspace_q[batch_index, cspace_index]
            X_jc = wp.transform(wp.vec3(), wp.quat_from_axis_angle(joint_axis, q))
        elif joint_type == WP_JOINT_PRISMATIC:
            cspace_index = link2cspace[link_index]
            q = cspace_q[batch_index, cspace_index]
            X_jc = wp.transform(joint_axis * q, wp.quat_identity())
        elif joint_type == WP_JOINT_FIXED:
            X_jc = wp.transform_identity()

        X_wc = X_wc * X_pj * X_jc * wp.transform_inverse(X_cj)
        
    link_transforms[batch_index, target_link_index] = X_wc


@wp.kernel
def eval_kinematics_with_velocities_and_axes_kernel(
        # inputs
        batch_cspace_q: wp.array(dtype=float, ndim=2),
        batch_cspace_qd: wp.array(dtype=float, ndim=2),
        num_links: wp.int32,
        joint_types: wp.array(dtype=int, ndim=1),
        joint_parents: wp.array(dtype=int, ndim=1),
        joint_transforms_in_parent_coords: wp.array(dtype=wp.transform, ndim=1),
        joint_transforms_in_child_coords: wp.array(dtype=wp.transform, ndim=1),
        local_joint_axes: wp.array(dtype=wp.vec3, ndim=1),
        link2cspace: wp.array(dtype=int, ndim=1),
        # outputs
        batch_link_transforms: wp.array(dtype=wp.transform, ndim=2),
        batch_joint_axes: wp.array(dtype=wp.vec3, ndim=2),
        batch_link_spatial_velocities: wp.array(dtype=wp.spatial_vector, ndim=2)):

    batch_index = wp.tid()

    for link_index in range(num_links):
        parent_index = joint_parents[link_index]
        parent_origin = wp.vec3()
        parent_spatial_velocity = wp.spatial_vector()
        X_parent2world = wp.transform_identity()
        if parent_index >= 0:
            X_parent2world = batch_link_transforms[batch_index, parent_index]
            parent_origin = wp.transform_get_translation(X_parent2world)
            parent_spatial_velocity = batch_link_spatial_velocities[batch_index, parent_index]

        local_joint_axis = local_joint_axes[link_index]
        X_joint2parent = joint_transforms_in_parent_coords[link_index]
        X_joint2child = joint_transforms_in_child_coords[link_index]

        joint_type = joint_types[link_index]
        cspace_index = link2cspace[link_index]
        if joint_type == WP_JOINT_REVOLUTE:
            q = batch_cspace_q[batch_index, cspace_index]
            qd = batch_cspace_qd[batch_index, cspace_index]

            X_child2joint = wp.transform(wp.vec3(), wp.quat_from_axis_angle(local_joint_axis, q))

        elif joint_type == WP_JOINT_PRISMATIC:
            q = batch_cspace_q[batch_index, cspace_index]
            qd = batch_cspace_qd[batch_index, cspace_index]

            X_child2joint = wp.transform(local_joint_axis * q, wp.quat_identity())

        elif joint_type == WP_JOINT_FIXED:
            X_child2joint = wp.transform_identity()

        X_joint2world = X_parent2world * X_joint2parent
        X_child2world = X_joint2world * X_child2joint * wp.transform_inverse(X_joint2child)

        child_origin = wp.transform_get_translation(X_child2world)
        parent_orig_to_child_orig = child_origin - parent_origin

        # Transport the inherited velocity to the child origin, then add the
        # joint motion. USD may offset the child origin from the joint pivot.
        parent_angular_velocity = wp.spatial_top(parent_spatial_velocity)
        parent_linear_velocity = wp.spatial_bottom(parent_spatial_velocity)
        linear_velocity = parent_linear_velocity + wp.cross(parent_angular_velocity, parent_orig_to_child_orig)

        angular_velocity = parent_angular_velocity
        if joint_type == WP_JOINT_REVOLUTE:
            # Revolute joint: angular velocity updates, linear Jacobian is cross product.
            joint_axis_in_world_coords = transform_vector(X_joint2world, local_joint_axis)
            angular_velocity = parent_angular_velocity + qd * joint_axis_in_world_coords
            joint_origin = wp.transform_get_translation(X_joint2world)
            linear_velocity += qd * wp.cross(joint_axis_in_world_coords, child_origin - joint_origin)
            batch_joint_axes[batch_index, cspace_index] = joint_axis_in_world_coords

        elif joint_type == WP_JOINT_PRISMATIC:
            # Prismatic joint: only linear velocity updates along the joint axis in world coords.
            joint_axis_in_world_coords = transform_vector(X_joint2world, local_joint_axis)
            linear_velocity = linear_velocity + qd * joint_axis_in_world_coords
            batch_joint_axes[batch_index, cspace_index] = joint_axis_in_world_coords

        spatial_velocity = wp.spatial_vector(angular_velocity, linear_velocity)

        # Write the outputs to memory.
        batch_link_transforms[batch_index, link_index] = X_child2world
        batch_link_spatial_velocities[batch_index, link_index] = spatial_velocity


@wp.kernel
def eval_kinematics_with_velocities_and_axes_multithreaded_kernel(
        # inputs
        batch_cspace_q: wp.array(dtype=float, ndim=2),
        batch_cspace_qd: wp.array(dtype=float, ndim=2),
        joint_types: wp.array(dtype=int, ndim=1),
        joint_parents: wp.array(dtype=int, ndim=1),
        joint_transforms_in_parent_coords: wp.array(dtype=wp.transform, ndim=1),
        joint_transforms_in_child_coords: wp.array(dtype=wp.transform, ndim=1),
        local_joint_axes: wp.array(dtype=wp.vec3, ndim=1),
        link_paths: wp.array(dtype=int, ndim=2),
        link2cspace: wp.array(dtype=int, ndim=1),
        # outputs
        batch_link_transforms: wp.array(dtype=wp.transform, ndim=2),
        batch_joint_axes: wp.array(dtype=wp.vec3, ndim=2),
        batch_link_spatial_velocities: wp.array(dtype=wp.spatial_vector, ndim=2)):

    batch_index, target_link_index = wp.tid()

    parent_origin = wp.vec3()
    parent_spatial_velocity = wp.spatial_vector()
    X_parent2world = wp.transform_identity()

    path_length = link_paths[target_link_index, 0]
    for i in range(path_length):
        link_index = link_paths[target_link_index, i+1]
        cspace_index = link2cspace[link_index]

        local_joint_axis = local_joint_axes[link_index]
        X_joint2parent = joint_transforms_in_parent_coords[link_index]
        X_joint2child = joint_transforms_in_child_coords[link_index]

        joint_type = joint_types[link_index]
        if joint_type == WP_JOINT_REVOLUTE:
            q = batch_cspace_q[batch_index, cspace_index]
            qd = batch_cspace_qd[batch_index, cspace_index]

            X_child2joint = wp.transform(wp.vec3(), wp.quat_from_axis_angle(local_joint_axis, q))

        elif joint_type == WP_JOINT_PRISMATIC:
            q = batch_cspace_q[batch_index, cspace_index]
            qd = batch_cspace_qd[batch_index, cspace_index]

            X_child2joint = wp.transform(local_joint_axis * q, wp.quat_identity())

        elif joint_type == WP_JOINT_FIXED:
            X_child2joint = wp.transform_identity()

        X_joint2world = X_parent2world * X_joint2parent
        X_child2world = X_joint2world * X_child2joint * wp.transform_inverse(X_joint2child)

        child_origin = wp.transform_get_translation(X_child2world)
        parent_orig_to_child_orig = child_origin - parent_origin

        parent_angular_velocity = wp.spatial_top(parent_spatial_velocity)
        parent_linear_velocity = wp.spatial_bottom(parent_spatial_velocity)
        linear_velocity = parent_linear_velocity + wp.cross(parent_angular_velocity, parent_orig_to_child_orig)

        angular_velocity = parent_angular_velocity
        if joint_type == WP_JOINT_REVOLUTE:
            joint_axis_in_world_coords = transform_vector(X_joint2world, local_joint_axis)
            angular_velocity = parent_angular_velocity + qd * joint_axis_in_world_coords
            joint_origin = wp.transform_get_translation(X_joint2world)
            linear_velocity += qd * wp.cross(joint_axis_in_world_coords, child_origin - joint_origin)

        elif joint_type == WP_JOINT_PRISMATIC:
            joint_axis_in_world_coords = transform_vector(X_joint2world, local_joint_axis)
            linear_velocity = linear_velocity + qd * joint_axis_in_world_coords

        spatial_velocity = wp.spatial_vector(angular_velocity, linear_velocity)

        # Setup variables for next cycle.
        X_parent2world = X_child2world
        parent_origin = child_origin
        parent_spatial_velocity = spatial_velocity

    # Write the outputs to memory.
    batch_link_transforms[batch_index, target_link_index] = X_child2world
    batch_link_spatial_velocities[batch_index, target_link_index] = spatial_velocity
    # Only the actuated link owns this slot. Fixed descendants may map to a
    # different preceding joint in legacy URDF traversal, causing write races.
    if joint_type == WP_JOINT_REVOLUTE or joint_type == WP_JOINT_PRISMATIC:
        batch_joint_axes[batch_index, cspace_index] = joint_axis_in_world_coords


@wp.kernel
def joint_axes_kernel(
        # inputs
        cspace2link: wp.array(dtype=int, ndim=1),
        link_transforms: wp.array(dtype=wp.transform, ndim=2),
        joint_transforms_in_child_coords: wp.array(dtype=wp.transform, ndim=1),
        local_joint_axes: wp.array(dtype=wp.vec3, ndim=1),
        # outputs
        link_joint_axes: wp.array(dtype=wp.vec3, ndim=2)):

    batch_i,joint_i = wp.tid()
    link_i = cspace2link[joint_i]
    X_wj = link_transforms[batch_i, link_i] * joint_transforms_in_child_coords[link_i]
    world_axis = transform_vector(X_wj, local_joint_axes[link_i])
    link_joint_axes[batch_i, joint_i] = world_axis


@wp.kernel
def jacobians_from_axes_kernel(
        # inputs
        cspace2link: wp.array(dtype=int, ndim=1),
        joint_types: wp.array(dtype=int, ndim=1),
        link_transforms: wp.array(dtype=wp.transform, ndim=2),
        joint_transforms_in_child_coords: wp.array(dtype=wp.transform, ndim=1),
        link_joint_axes: wp.array(dtype=wp.vec3, ndim=2),
        link_ancestory_matrix: wp.array(dtype=int, ndim=2),
        # outputs
        link_jacobians: wp.array(dtype=wp.vec3, ndim=3)):

    # link_i is the link we're taking the Jacobian for, and joint_link_i is the link corresponding
    # to the joint we're perturbing (the particular column of the Jacobian).
    batch_i,link_i,joint_i = wp.tid()
    joint_link_i = cspace2link[joint_i]

    jt = joint_types[joint_link_i]
    if jt == WP_JOINT_PRISMATIC:
        # Prismatic: positional Jacobian is the axis direction for the joint's own link
        # and all descendants. The ancestry matrix excludes self (link_i == joint_link_i),
        # but a prismatic joint translates its own link, so we check both.
        if link_ancestory_matrix[joint_link_i, link_i] == 0 and joint_link_i != link_i:
            return
        a = link_joint_axes[batch_i, joint_i]
        link_jacobians[batch_i, link_i, joint_i] = a
    else:
        # The child's origin can be offset from the USD joint's pivot, so its
        # own revolute joint can contribute to its positional Jacobian too.
        if link_ancestory_matrix[joint_link_i, link_i] == 0 and joint_link_i != link_i:
            return
        joint_transform = link_transforms[batch_i, joint_link_i] * joint_transforms_in_child_coords[joint_link_i]
        o = wp.transform_get_translation(joint_transform)
        e = wp.transform_get_translation(link_transforms[batch_i, link_i])
        p = e - o
        a = link_joint_axes[batch_i, joint_i]
        link_jacobians[batch_i, link_i, joint_i] = cross(a, p)


class KinematicsBase(object):
    """ Base class for kinematics implementations.
    
    Enables easily swapping between different underlying implementations.

    Note that object oriented abstractions don't affect performance since all python is ignored when
    creating Warp's cuda graphs. The graph is just the list of kernels, independent of the python
    interfacing structures used to organize the memory and launch the kernels.

    Forward kinematics (FK) here refers to the calculation of transforms and spacial velocities for
    each of the links. Additional, (using that information) we can calculate the Jacobians of the
    transforms as well.
    """
    def __init__(self, urdf_path, batch_size, device, verbose,
                 base_fixture_variant=None, usd_variants=None):
        self.device = device
        self.batch_size = batch_size

        setup_torch_to_use_warp_streams(verbose=verbose)

        source_ext = os.path.splitext(str(urdf_path))[1].lower()
        is_usd = source_ext in (".usd", ".usda", ".usdc")

        if verbose:
            print("<parsing the USD>" if is_usd else "<parsing the URDF>")
        self.builder = ModelBuilder()

        if verbose:
            print("model_path:", urdf_path)
        parser = parse_usd if is_usd else parse_urdf
        if is_usd:
            self.urdf_info = parser(
                urdf_path, self.builder, wp.transform_identity(),
                include_collisions=False, verbose=verbose,
                base_fixture_variant=base_fixture_variant,
                usd_variants=usd_variants)
        else:
            self.urdf_info = parser(
                urdf_path, self.builder, wp.transform_identity(),
                include_collisions=False, verbose=verbose)
        self.model = self.builder.finalize(self.device)
        self.link_index_map = self.urdf_info.link_index_map
        self.link_names = [name for name in self.urdf_info.link_index_map]

        # Make some of the kinematics information that's not already in the model accessible from
        # the device.
        self.cspace2link = wp.array(self.urdf_info.cspace2link, dtype=int, device=self.device)
        self.link2cspace = wp.array(self.urdf_info.link2cspace, dtype=int, device=self.device)
        self.cspace_joint_limits = wp.array(self.urdf_info.cspace_joint_limits, dtype=float, device=self.device)

        # Aliases for kinematics info from model with more explicit names.
        self.joint_types = self.model.joint_type
        self.joint_parents = self.model.joint_parent
        self.joint_transforms_in_parent_coords = self.model.joint_X_p
        self.joint_transforms_in_child_coords = self.model.joint_X_c

        # NOTE: Warp > 0.7.2 made a change so that fixed joints are removed
        # from self.model.joint_axis. This breaks our kinematics kernels. The fix
        # is to reinject [0,0,0] (fixed joint axis) for every fixed joint at the right
        # location in the joint_axis array.

        # Get the total number of joints including fixed joints
        num_joints = self.joint_types.shape[0]

        # Allocate a 2D numpy array with 0s
        local_joint_axes_np = np.zeros((num_joints, 3))

        # Create numpy array for non-fixed joint axis data
        local_articulated_joint_axes_np = self.model.joint_axis.numpy()

        # Find where joint_types are not equal to 3 (3 indicates a fixed joint) 
        joint_types_np = self.joint_types.numpy()
        non_fixed_joint_indices = np.where(joint_types_np!=3)[0]

        # Inject non-fixed joint axis data into the full joint axes data array
        local_joint_axes_np[non_fixed_joint_indices] = local_articulated_joint_axes_np

        # Convert the numpy joint axis data to warp array
        self.local_joint_axes = wp.array(local_joint_axes_np, dtype=wp.vec3, device=self.device)

        self.cspace_dim = len(self.model.joint_q)
        self.num_links = len(self.model.joint_type)

        # Extract the link paths and dependencies.
        self.link_paths_numpy = extract_link_paths(self.joint_parents.numpy())
        self.link_paths = paths_to_warp(self.link_paths_numpy, device=self.device)
        self.link_ancestory_matrix = make_ancestory_matrix_from_paths(self.link_paths_numpy, device=self.device)

        # TODO: remove this section once the slowdown is debugged. It's currently identified to be in the 
        # torch solve. 
        #
        # Somehow having just the right amount of extra allocated memory makes fabrics run faster...
        # Doesn't affect the kinematics benchmarks, just the fabrics benchmark.
        extra_floats = 378000  # = 2*batch_size*self.num_links*self.cspace_dim*3 for batch 1000 on franka
        # The following bracket the separation point between fast and slow.
        #extra_floats = 336000  # fast
        #extra_floats = 335000  # slow
        #extra_floats = 100*335000  # large
        self.extra_memory = wp.zeros(shape=extra_floats, dtype=float, device=self.device)
                
    def get_cspace_index(self, joint_name):
        return self.urdf_info.cspace_name2index_map[joint_name]

    def get_link_index(self, link_name):
        return self.link_index_map[link_name]

    # TODO: update this interface
    def eval(self, batch_q, batch_qd, velocities, jacobians):
        """ Primary interface to evaluation that deriving classes should implement.

        Evaluation should support all combinations of true / false values for velocities
        and jacobians. If both are false, then by default it should just compute the forward
        kinematic link transforms. If velocities is true, then it should additionally compute
        the link spatial velocities (angular and linear). If jacobians is true, it should 
        compute both positional and rotational jacobians for each link. Note that rotational 
        jacobians are often just represented as a collection of joint axes in root coordinates
        (the exponential map Jacobian).
        """
        raise NotImplementedError()


class Kinematics(KinematicsBase):
    def __init__(self, urdf_path, batch_size, thread_across_links=True,
                 device="cuda", verbose=False, base_fixture_variant=None,
                 usd_variants=None):
        super().__init__(
            urdf_path, batch_size, device, verbose,
            base_fixture_variant=base_fixture_variant,
            usd_variants=usd_variants)

        self.thread_across_links = thread_across_links
        self._allocate_workspace()

    def create_workspace(self, *, initialize: bool = True) -> "Kinematics":
        """Share the read-only robot model with independent FK buffers and adjoints.

        Each live Warp tape must own its workspace through retained backward
        calls. Only immutable model data is shared.

        Args:
            initialize: Zero all buffers immediately. If false, FK initializes
                its outputs during evaluation; callers must seed adjoints before
                backward. This avoids redundant clears during CUDA capture.

        Returns:
            Kinematics using the same model, device and batch capacity, with
            independent mutable buffers and Torch views.
        """
        workspace = copy(self)
        workspace._allocate_workspace(torch_storage=True, initialize=initialize)
        return workspace

    def _allocate_workspace(self, *, torch_storage: bool = False, initialize: bool = True) -> None:
        self.active_batch_size = None
        self._initialize_jacobians = not initialize
        buffers = (
            ("batch_link_transforms", (self.batch_size, self.num_links, 7), wp.transform),
            ("batch_link_spatial_velocities", (self.batch_size, self.num_links, 6), wp.spatial_vector),
            ("batch_joint_axes", (self.batch_size, self.cspace_dim, 3), wp.vec3),
            ("batch_link_jacobians", (self.batch_size, self.num_links, self.cspace_dim, 3), wp.vec3),
        )
        if torch_storage:
            # Torch's graph pool keeps this allocation alive across replays.
            # Disjoint views avoid separate Warp allocation/free nodes for
            # every captured forward. Eager workspaces start with one clear.
            sizes = [prod(shape) for _, shape, _ in buffers]
            allocate = torch.zeros if initialize else torch.empty
            storage = allocate(
                2 * sum(sizes),
                dtype=torch.float32,
                device=wp.torch.device_to_torch(wp.get_device(self.device)),
            )
            values, gradients = storage.split(sum(sizes))
            for (name, shape, dtype), value, gradient in zip(
                buffers, values.split(sizes), gradients.split(sizes), strict=True
            ):
                tensor = value.view(shape).requires_grad_()
                tensor.grad = gradient.view(shape)
                array = wp.torch.from_torch(tensor, dtype=dtype, grad=tensor.grad)
                setattr(self, name, array)
                setattr(self, name + "_torch", tensor)
        else:
            for name, shape, dtype in buffers:
                array = wp.zeros(shape=shape[:-1], dtype=dtype, device=self.device, requires_grad=True)
                setattr(self, name, array)
                setattr(self, name + "_torch", warp_to_torch(array))

    def eval(self, batch_q, batch_qd=None, jacobians=False, thread_across_links=None):
        """ Evaluate the kinematics given the provide information.

        There are a number of different configurations for this eval.
        1. Transforms only kinematics: eval(batch_q)
        2. Transforms with spatial velocities eval(batch_q, batch_qd)
        3. Include Jacobians: eval(..., jacobians=True)

        Additionally, on construction the Kinematics object's thread_across_links can be
        set to True to multithread the computations across the links. That object-level attribute can
        be overridded per call to eval() using:

        4. Multithread across links eval(..., thread_across_links=True)
        """
        self.active_batch_size = min(batch_q.shape[0], self.batch_size)
        if thread_across_links is None:
            thread_across_links = self.thread_across_links
        if batch_qd is not None:
            if thread_across_links:
                self._fk_transforms_with_spatial_velocities_multithreaded(batch_q, batch_qd)
            else:
                self._fk_transforms_with_spatial_velocities(batch_q, batch_qd)
        else:
            if thread_across_links:
                self._fk_transforms_multithreaded(batch_q)
            else:
                self._fk_transforms(batch_q)

            if jacobians:
                self._axes_from_fk_transforms()

        if jacobians:
            self._jacobians_from_axes()

    def eval_jacobians(self) -> None:
        """Evaluate positional Jacobians using the most recent FK transforms."""
        self._axes_from_fk_transforms()
        self._jacobians_from_axes()

    def fd_position_jacobian_torch(self, q_torch, link_index, 
            eps=1e-4, 
            thread_across_links=None):
        d = len(q_torch)  # Dimension of the C-space
        if d != self.cspace_dim:
            raise RuntimeError("q_torch has the wrong number of dimensions. Found {}, should be {}".format(
                d, self.cspace_dim))

        # Construct a batch of configs for computing the fd Jacobian in parallel. The first d batch
        # configurations are perturbed, and final d+1st config is the original config.
        batch_q_torch = q_torch.repeat(d+1, 1)
        batch_q_torch[:d,:] += eps * torch.eye(d)

        # Compute the FK for the batch and extract the positions.
        self.eval(wp.torch.from_torch(batch_q_torch), thread_across_links=thread_across_links)
        X = self.batch_link_transforms_torch[:(d+1), link_index, :3]

        # Compute the Jacobian transpose using finite-differencing of the perturbed positions.
        Jt = (X[:-1,:] - X[-1,:].repeat(d,1)) / eps
        return Jt.t()  # Return the transpose of that.

    def _fk_transforms(self, batch_q):
        wp.launch(kernel=link_transforms_kernel,
                  dim=self.active_batch_size,
                  inputs=[
                      batch_q,
                      self.num_links,
                      self.joint_types,
                      self.joint_parents,
                      self.joint_transforms_in_parent_coords,
                      self.joint_transforms_in_child_coords,
                      self.local_joint_axes,
                      self.link2cspace],
                  outputs=[
                      self.batch_link_transforms],
                  device=self.device)

    def _fk_transforms_multithreaded(self, batch_q):
        wp.launch(kernel=link_transforms_multithreaded_kernel,
                  dim=(self.active_batch_size, self.num_links),
                  inputs=[
                      batch_q,
                      self.joint_types,
                      self.joint_parents,
                      self.joint_transforms_in_parent_coords,
                      self.joint_transforms_in_child_coords,
                      self.local_joint_axes,
                      self.link_paths,
                      self.link2cspace,
                      self.batch_link_transforms],
                  device=self.device)

    def _fk_transforms_with_spatial_velocities(self, batch_q, batch_qd):
        wp.launch(kernel=eval_kinematics_with_velocities_and_axes_kernel,
                  dim=self.active_batch_size,
                  inputs=[
                      batch_q,
                      batch_qd,
                      self.joint_types.shape[0],  # num links
                      self.joint_types,
                      self.joint_parents,
                      self.joint_transforms_in_parent_coords,
                      self.joint_transforms_in_child_coords,
                      self.local_joint_axes,
                      self.link2cspace,
                      self.batch_link_transforms,
                      self.batch_joint_axes,
                      self.batch_link_spatial_velocities],
                  device=self.device)
        return self.batch_link_transforms, self.batch_link_spatial_velocities

    def _fk_transforms_with_spatial_velocities_multithreaded(self, batch_q, batch_qd):
        wp.launch(kernel=eval_kinematics_with_velocities_and_axes_multithreaded_kernel,
                  dim=(self.active_batch_size, self.num_links),
                  inputs=[
                      batch_q,
                      batch_qd,
                      self.joint_types,
                      self.joint_parents,
                      self.joint_transforms_in_parent_coords,
                      self.joint_transforms_in_child_coords,
                      self.local_joint_axes,
                      self.link_paths,
                      self.link2cspace,
                      self.batch_link_transforms,
                      self.batch_joint_axes,
                      self.batch_link_spatial_velocities],
                  device=self.device)
        return self.batch_link_transforms, self.batch_link_spatial_velocities

    def _axes_from_fk_transforms(self):
        wp.launch(kernel=joint_axes_kernel,
                  dim=(self.active_batch_size, self.cspace_dim),
                  inputs=[
                      self.cspace2link,
                      self.batch_link_transforms,
                      self.joint_transforms_in_child_coords,
                      self.local_joint_axes],
                  outputs=[self.batch_joint_axes], 
                  device=self.device)

    def _jacobians_from_axes(self):
        if self._initialize_jacobians:
            self.batch_link_jacobians.zero_()
        wp.launch(kernel=jacobians_from_axes_kernel,
                  dim=(self.active_batch_size, self.num_links, self.cspace_dim),
                  inputs=[self.cspace2link, self.joint_types, self.batch_link_transforms,
                          self.joint_transforms_in_child_coords,
                          self.batch_joint_axes, self.link_ancestory_matrix],
                  outputs=[self.batch_link_jacobians],
                  device=self.device)


#======================================================================================
# Everything below is legacy, retained for benchmarking purposes
#======================================================================================


@wp.kernel
def task_space_velocities_from_jacobians_kernel(
        # Inputs
        batch_qd: wp.array(dtype=float, ndim=2),
        cspace_dim: int,
        batch_link_jacobians: wp.array(dtype=wp.vec3, ndim=3),
        batch_link_origin_velocities: wp.array(dtype=wp.vec3, ndim=2)):
        
    batch_index, link_index = wp.tid()

    qd = batch_qd[batch_index]
    J = batch_link_jacobians[batch_index, link_index]
    v = vec3()
    for i in range(cspace_dim):
        v += J[i] * qd[i]
    batch_link_origin_velocities[batch_index, link_index] = v


class KinematicsNoVelocities(KinematicsBase):
    """ Implements the portion of the kinematics API that doesn't include velocities.
    """
    def __init__(self, urdf_path, batch_size, thread_across_links=True, device="cuda", verbose=False):
        super().__init__(urdf_path, batch_size, device, verbose)

        self.thread_across_links = thread_across_links

        # Output space
        self.batch_link_transforms = wp.zeros(shape=(batch_size, self.num_links), dtype=wp.transform,
                device=self.device)
        self.batch_joint_axes = wp.zeros(shape=(batch_size, self.cspace_dim), dtype=wp.vec3,
                device=self.device)
        self.batch_link_jacobians = wp.zeros(shape=(batch_size, self.num_links, self.cspace_dim),
                dtype=wp.vec3, device=self.device)

    def eval_link_transforms(self, batch_q):
        if self.thread_across_links:
            self._fk_transforms_multithreaded(batch_q)
        else:
            self._fk_transforms(batch_q)
        return self.batch_link_transforms

    def eval_link_transforms_with_jacobians(self, batch_q):
        self.eval_link_transforms(batch_q)
        self._axes_from_fk_transforms()
        self._jacobians_from_axes()

    def _fk_transforms(self, batch_q):
        wp.launch(kernel=link_transforms_kernel,
                  dim=self.batch_size,
                  inputs=[    
                      batch_q,
                      self.num_links,
                      self.joint_types,
                      self.joint_parents,
                      self.joint_transforms_in_parent_coords,
                      self.local_joint_axes,
                      self.batch_link_transforms],
                  device=self.device)

    def _fk_transforms_multithreaded(self, batch_q):
        wp.launch(kernel=link_transforms_multithreaded_kernel,
                  dim=(self.batch_size, self.num_links),
                  inputs=[    
                      batch_q,
                      self.joint_types,
                      self.joint_parents,
                      self.joint_transforms_in_parent_coords,
                      self.local_joint_axes,
                      self.link_paths,
                      self.batch_link_transforms],
                  device=self.device)

    def _axes_from_fk_transforms(self):
        wp.launch(kernel=joint_axes_kernel,
                  dim=(self.batch_size, self.cspace_dim),
                  inputs=[self.cspace2link, self.batch_link_transforms, self.local_joint_axes, self.batch_joint_axes], 
                  device=self.device)

    def _jacobians_from_axes(self):
        wp.launch(kernel=jacobians_from_axes_kernel,
                  dim=(self.batch_size, self.num_links, self.cspace_dim),
                  inputs=[self.cspace2link, self.batch_link_transforms, self.batch_joint_axes, self.batch_link_jacobians], 
                  device=self.device)

class KinematicsStagewise(KinematicsNoVelocities):
    """ A stagewise implementation of kinematics using separate kernels to compute many incremental
    parts.

    Stages:
    - forward pass link transforms (optionally multithreaded)
    - compute joint axes from link transforms (not this is the rotational Jacobian)
    - compute jacobians from joint axes and link tranforms
    - calculates link origin velocities from Jacobians xd = J qd

    Note: Should calculate spatial velocities from Jacobians using xd = J qd (using the axes as the
    rotational Jacobian).
    """
    def __init__(self, urdf_path, batch_size, thread_across_links=True, device="cuda", verbose=False):
        super().__init__(urdf_path, batch_size, thread_across_links, device, verbose)

        # Output space
        self.batch_link_origin_velocities = wp.zeros(
                shape=(batch_size, self.num_links),
                dtype=wp.vec3,
                device=self.device)

    def eval_link_transforms_with_spatial_velocities(self, batch_q, batch_qd):
        """ Warning: currently this method returns link origin velocities rather than spatial
        velocites.
        """
        self.eval_link_transforms_with_jacobians(batch_q)
        self._task_space_velocities_from_jacobians(batch_qd)
        return self.batch_link_transforms, self.batch_link_origin_velocities

    def eval_link_transforms_with_spatial_velocities_and_jacobians(self, batch_q, batch_qd):
        # Jacobians are computed as a substep of calculating the velocities.
        self.eval_link_transforms_with_spatial_velocities(batch_q, batch_qd)
        return self.batch_link_transforms, self.batch_link_origin_velocities, self.batch_link_jacobians

    def _task_space_velocities_from_jacobians(self, batch_qd):
        """ Calculates each link origin's linear velocity.
        
        Assumes the Jacobians have already been calculated for each of the links. 
        """
        wp.launch(kernel=task_space_velocities_from_jacobians_kernel,
                  dim=(self.batch_size, self.num_links),
                  inputs=[
                      batch_qd,
                      self.cspace_dim,
                      self.batch_link_jacobians,
                      self.batch_link_origin_velocities],
                  device=self.device)


class KinematicsOrigInterface(KinematicsNoVelocities):
    def __init__(self, urdf_path, batch_size, thread_across_links=True, device="cuda", verbose=False):
        super().__init__(urdf_path, batch_size, thread_across_links, device, verbose)

        # Output space
        self.batch_link_transforms = wp.zeros(shape=(batch_size, self.num_links), dtype=wp.transform,
                device=self.device)
        self.batch_link_spatial_velocities = wp.zeros(shape=(batch_size, self.num_links),
                dtype=wp.spatial_vector, device=self.device)
        self.batch_joint_axes = wp.zeros(shape=(batch_size, self.cspace_dim), dtype=wp.vec3,
                device=self.device)
        self.batch_link_jacobians = wp.zeros(shape=(batch_size, self.num_links, self.cspace_dim),
                dtype=wp.vec3, device=self.device)

    def eval_link_transforms_with_spatial_velocities(self, batch_q, batch_qd):
        if self.thread_across_links:
            return self._fk_transforms_with_spatial_velocities_multithreaded(batch_q, batch_qd)
        else:
            return self._fk_transforms_with_spatial_velocities(batch_q, batch_qd)

    def eval_link_transforms_with_spatial_velocities_and_jacobians(self, batch_q, batch_qd):
        self.eval_link_transforms_with_spatial_velocities(batch_q, batch_qd)
        self._jacobians_from_axes()
        return self.batch_link_transforms, self.batch_link_spatial_velocities, self.batch_link_jacobians

    def eval_fk_with_jacobians(self, batch_q, batch_qd):
        return self.eval_link_transforms_with_spatial_velocities_and_jacobians(batch_q, batch_qd)

    def _fk_transforms_with_spatial_velocities_multithreaded(self, batch_q, batch_qd):
        wp.launch(kernel=eval_kinematics_with_velocities_and_axes_multithreaded_kernel,
                  dim=(self.batch_size, self.num_links),
                  inputs=[    
                      batch_q,
                      batch_qd,
                      self.joint_types,
                      self.joint_parents,
                      self.joint_transforms_in_parent_coords,
                      self.local_joint_axes,
                      self.link_paths,
                      self.batch_link_transforms,
                      self.batch_joint_axes,
                      self.batch_link_spatial_velocities],
                  device=self.device)
        return self.batch_link_transforms, self.batch_link_spatial_velocities

    def _fk_transforms_with_spatial_velocities(self, batch_q, batch_qd):
        wp.launch(kernel=eval_kinematics_with_velocities_and_axes_kernel,
                  dim=self.batch_size,
                  inputs=[    
                      batch_q,
                      batch_qd,
                      self.joint_types.shape[0],  # num links
                      self.joint_types,
                      self.joint_parents,
                      self.joint_transforms_in_parent_coords,
                      self.local_joint_axes,
                      self.batch_link_transforms,
                      self.batch_joint_axes,
                      self.batch_link_spatial_velocities],
                  device=self.device)
        return self.batch_link_transforms, self.batch_link_spatial_velocities


if __name__ == "__main__":
    #===============================================================================================
    # Unit tests. These need to be in the same file as the kernels and helper functions because
    # helper methods can only be called from kernels in the same file.
    #===============================================================================================

    import argparse
    import math
    import os
    import unittest

    import torch

    from fabrics_sim.prod.import_urdf import parse_urdf_annotated as parse_urdf
    from fabrics_sim.prod.test_helpers import load_franka
    from fabrics_sim.utils.path_utils import get_urdf_path


    node_name = "kinematics"
    parser = argparse.ArgumentParser(node_name)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help=("Turns on the verbose flag in any given test."),
    )
    args,_ = parser.parse_known_args()


    @wp.kernel
    def calc_link_space_state_kernel(
            # Inputs
            batch_link_transforms: wp.array(dtype=wp.transform, ndim=2),
            batch_link_jacobians: wp.array(dtype=wp.vec3, ndim=3),
            link_index: int,
            cspace_dim: int,
            batch_qd: wp.array(dtype=float, ndim=2),
            # Outputs
            batch_J: wp.array(dtype=wp.vec3, ndim=2),
            batch_x: wp.array(dtype=wp.vec3, ndim=1),
            batch_xd: wp.array(dtype=wp.vec3, ndim=1)):
        batch_index = wp.tid()
        batch_x[batch_index] = wp.transform_get_translation(batch_link_transforms[batch_index, link_index])
        qd = batch_qd[batch_index]
        J = batch_link_jacobians[batch_index, link_index]
        v = vec3()
        for i in range(cspace_dim):
            batch_J[batch_index,i] = J[i]
            v += J[i] * qd[i]
        batch_xd[batch_index] = v


    class KinTestBase(unittest.TestCase):
        @classmethod
        def setUpClass(self):
            self.verbose = args.verbose

            self.device = "cuda"
            self.batch_size = 10

            home_config = [0.00, -1.3, 0.00, -2.87, 0.00, 2.00, 0.75]
            home_q = torch.tensor(home_config, requires_grad=False, device=self.device, dtype=torch.float)
            self.batch_q = wp.torch.from_torch(home_q.repeat([self.batch_size, 1]))
            self.batch_qd = wp.zeros_like(self.batch_q)
            batch_qd_torch = wp.torch.to_torch(self.batch_qd)
            batch_qd_torch += torch.randn(batch_qd_torch.shape, device=self.device)


    class KinematicsBaseTest(KinTestBase):
        @classmethod
        def setUpClass(self):
            super().setUpClass()
            self.urdf_path = get_urdf_path("franka", "franka.urdf")
            self.kinematics_base = KinematicsBase(self.urdf_path, self.batch_size, self.device, verbose=self.verbose)

        def test_extract_link_paths(self):
            if self.verbose:
                print("link_paths:\n", self.kinematics_base.link_paths)
                print("links:")
                for i, name in enumerate(self.kinematics_base.link_names):
                    print("{}) {}".format(i, name))


    class KinematicsTest(KinTestBase):
        def run_test_eval_kinematics_with_velocities_and_axes_kernel(self,
                test_version, thread_across_links):
            verbose = self.verbose
            
            device = "cuda"
            batch_size = 10
            batch_index = 3
            kinematics, batch_cspace_q = load_franka(batch_size=batch_size, device=device, verbose=verbose)

            batch_cspace_qd = wp.zeros_like(batch_cspace_q)
            batch_cspace_qd_torch = wp.torch.to_torch(batch_cspace_qd)

            if test_version == "randn_qd":
                batch_cspace_qd_torch += torch.randn(batch_cspace_qd_torch.shape, device=device)
            elif test_version == "axis_aligned_qd":
                batch_cspace_qd_torch[batch_index, 0] = 2. # Swing the base
                batch_cspace_qd_torch[batch_index, 3] = 4. # Bend elbow
            else:
                raise RuntimeError("unrecognized test version: %s" % test_version) 

            batch_link_transforms, batch_link_spatial_velocities = kinematics.eval_fk(
                    batch_cspace_q, batch_cspace_qd, thread_across_links)

            batch_link_transforms_torch = wp.torch.to_torch(batch_link_transforms)
            batch_link_spatial_velocities_torch = wp.torch.to_torch(batch_link_spatial_velocities)

            link_name = "right_gripper"
            link_index = kinematics.get_link_index(link_name)
            if verbose:
                print("batch_index: %s" % batch_index, "link_name: %s" % link_name, "link_index: %s" % link_index, sep=",")

            expected_lt = torch.tensor(
                    [2.6780e-01, -9.8703e-08,  4.2836e-01,  1.7291e-02, -9.7682e-01, 3.7758e-03, -2.1331e-01],
                    device=device)

            lt = batch_link_transforms_torch[batch_index, link_index]
            lt_err = torch.linalg.norm(expected_lt - lt).item()

            if verbose:
                print("link transform:", lt)
                print("expected link transform:", expected_lt)
                print("error norm:", lt_err)
            self.assertAlmostEqual(0., lt_err, delta=1e-5)

            if verbose:
                print()
                print("link_transform (position): (%.2f, %.2f, %.2f)" % (lt[0], lt[1], lt[2]))
                print("select spatial vel:", batch_link_spatial_velocities_torch[batch_index, link_index])

            # Verifying the velocities by computing Jacobians. We additionally compute the link transforms again
            # using a previous FK implementation so we can compare and validate the new forward kinematics..
            batch_link_transforms_compare, batch_link_jacobians = kinematics.eval_with_jacobians(batch_cspace_q)

            batch_J = wp.zeros(shape=(batch_size, kinematics.cspace_dim), dtype=wp.vec3, device=device)
            batch_x = wp.zeros(shape=batch_size, dtype=wp.vec3, device=device)
            batch_xd = wp.zeros(shape=batch_size, dtype=wp.vec3, device=device)

            wp.launch(kernel=calc_link_space_state_kernel,
                    dim=batch_size,
                    inputs=[
                        batch_link_transforms_compare,
                        batch_link_jacobians,
                        link_index,  # Corresponds to "right_gripper" per the above.
                        kinematics.cspace_dim,
                        batch_cspace_qd,
                        batch_J,
                        batch_x,
                        batch_xd],
                    device=device)

            batch_x_torch = wp.torch.to_torch(batch_x)
            batch_xd_torch = wp.torch.to_torch(batch_xd)

            if verbose:
                print("----------------")
                print("select x:", batch_x_torch[batch_index])
                print("select xd:", batch_xd_torch[batch_index])
                print("------- summary ---------")

            lv = batch_link_spatial_velocities_torch[batch_index, link_index, 3:]
            elv = batch_xd_torch[batch_index]  # Expected
            if verbose:
                print("computed linear vel: (%.2f, %.2f, %.2f)" % (lv[0], lv[1], lv[2]))
                print("expected linear vel: (%.2f, %.2f, %.2f)" % (elv[0], elv[1], elv[2]))
            d = elv - lv
            lv_err = torch.linalg.norm(d)
            if verbose:
                print("diff:", d)
                print("err:", lv_err)
            self.assertAlmostEqual(0., lv_err, delta=1e-7)

            if verbose:
                print("--------- more ------------")
                print("joint_types:\n", kinematics.joint_types)
                print(batch_link_spatial_velocities_torch[batch_index])

        def test_eval_kinematics_with_velocities_and_axes_kernel_randn_qd(self):
            self.run_test_eval_kinematics_with_velocities_and_axes_kernel(test_version="randn_qd")

        def test_eval_kinematics_with_velocities_and_axes_kernel_axis_aligned_qd(self):
            self.run_test_eval_kinematics_with_velocities_and_axes_kernel(test_version="axis_aligned_qd")

        def test_eval_kinematics_with_velocities_and_axes_multithreaded_kernel(self):
            self.run_test_eval_kinematics_with_velocities_and_axes_kernel(
                    test_version="randn_qd",
                    thread_across_links=True)

        def test_eval_fk_jacobians(self):
            verbose = self.verbose
            device = "cuda"
            batch_size = 10
            kinematics, batch_cspace_q = load_franka(batch_size=batch_size, device=device, verbose=verbose)

            batch_index = 3
            link_index = kinematics.get_link_index("right_gripper")

            batch_cspace_qd = wp.zeros_like(batch_cspace_q)
            batch_cspace_qd_torch = wp.torch.to_torch(batch_cspace_qd)
            batch_cspace_qd_torch += torch.randn(batch_cspace_qd_torch.shape, device=device)

            batch_joint_axes_torch = wp.torch.to_torch(kinematics.batch_joint_axes)
            batch_link_jacobians = wp.torch.to_torch(kinematics.batch_link_jacobians)

            print("----------------------------------")
            print("kinematics.eval_fk_with_jacobians()")
            kinematics.eval_fk_with_jacobians(batch_cspace_q, batch_cspace_qd)

            axes = batch_joint_axes_torch[batch_index].detach()
            jacobian = batch_joint_axes_torch[batch_index].detach()

            print("joint axes for index %d" % batch_index)
            print(axes)
            print("jacobian:")
            print(jacobian)
            
            print("----------------------------------")
            print("kinematics.eval_with_jacobians()")
            kinematics.eval_with_jacobians(batch_cspace_q)

            expected_axes = batch_joint_axes_torch[batch_index].detach()
            expected_jacobian = batch_joint_axes_torch[batch_index].detach()

            print("joint axes for index %d" % batch_index)
            print(expected_axes)
            print("jacobian:")
            print(expected_jacobian)

            print("====================================")
            print("axes diff:", (axes - expected_axes))
            print("|axes diff|:", torch.linalg.norm(axes - expected_axes))
            print("jacobian diff:", (jacobian - expected_jacobian))
            print("|jacobian diff|:", torch.linalg.norm(jacobian - expected_jacobian))

    
    class KinematicsStagewiseTest(KinTestBase):
        @classmethod
        def setUpClass(self):
            super().setUpClass()
            self.urdf_path = get_urdf_path("franka", "franka_with_right_gripper.urdf")
            self.kinematics_full_state = KinematicsOrigInterface(self.urdf_path, self.batch_size, self.device, verbose=self.verbose)
            self.kinematics_stagewise = KinematicsStagewise(self.urdf_path, self.batch_size, self.device, verbose=self.verbose)

            self.batch_index = 3
            self.link_index = self.kinematics_full_state.get_link_index("right_gripper")

        def test_fk_transforms(self):
            if self.verbose:
                print("----------------------------------")
                print("kinematics.eval_fk_with_jacobians()")
            batch_link_transforms = self.kinematics_stagewise.fk_transforms(self.batch_q)
            batch_link_transforms_torch = wp.torch.to_torch(batch_link_transforms)
            x = batch_link_transforms_torch[self.batch_index, self.link_index][:3]
            if self.verbose: print("  select x:", x)

            batch_link_transforms,_ = self.kinematics_full_state.fk_transforms_with_spatial_velocities(
                    self.batch_q, self.batch_qd)
            batch_link_transforms_torch = wp.torch.to_torch(batch_link_transforms)
            expected_x = batch_link_transforms_torch[self.batch_index, self.link_index][:3]
            if self.verbose: print("expected x:", x)

            err = torch.linalg.norm(expected_x - x).item()
            if self.verbose: print("err:", err)
            self.assertAlmostEqual(0., err, delta=1e-7)

        def test_fk_transforms_multithreaded(self):
            if self.verbose:
                print("----------------------------------")
                print("kinematics.eval_fk_with_jacobians()")
            batch_link_transforms = self.kinematics_stagewise.fk_transforms_multithreaded(self.batch_q)
            x = (wp.torch.to_torch(batch_link_transforms))[self.batch_index, self.link_index][:3]
            if self.verbose: print("  select x:", x)

            batch_link_transforms,_ = self.kinematics_full_state.fk_transforms_with_spatial_velocities(
                    self.batch_q, self.batch_qd)
            expected_x = (wp.torch.to_torch(batch_link_transforms))[self.batch_index, self.link_index][:3]
            if self.verbose: print("expected x:", expected_x)

            err = torch.linalg.norm(expected_x - x).item()
            if self.verbose: print("err:", err)
            self.assertAlmostEqual(0., err, delta=1e-7)

        def test_task_space_velocities(self):
            if self.verbose:
                print("----------------------------------")
                print("kinematics.eval_fk_with_jacobians()")
            self.kinematics_stagewise.fk_transforms_with_jacobians(self.batch_q)
            self.kinematics_stagewise.task_space_velocities(self.batch_qd)

            batch_link_origin_velocities_torch = wp.torch.to_torch(self.kinematics_stagewise.batch_link_origin_velocities)
            xd = batch_link_origin_velocities_torch[self.batch_index, self.link_index]
            if self.verbose: print("  select xd:", xd)

            ret = self.kinematics_full_state.fk_transforms_velocities_jacobians(self.batch_q, self.batch_qd)
            expected_batch_link_spatial_velocities_torch = wp.torch.to_torch(ret[1])
            expected_xd = expected_batch_link_spatial_velocities_torch[self.batch_index, self.link_index, 3:]
            if self.verbose: print("expected xd:", expected_xd)

            err = torch.linalg.norm(expected_xd - xd)
            if self.verbose: print("err:", err)
            self.assertAlmostEqual(0., err, delta=1e-7)


    wp.init()
    print("+++ Current cache directory: ", wp.config.kernel_cache_dir)
    unittest.main()
