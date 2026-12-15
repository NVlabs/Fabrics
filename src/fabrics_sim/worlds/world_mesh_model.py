import os
from typing import Literal
import warp as wp
import torch
import yaml
import time

from fabrics_sim.utils.path_utils import get_world_path
from fabrics_sim.worlds.geometry_registry import GeometryRegistry


@wp.kernel
def scale_mesh_points(
    # inputs
    source_points: wp.array(dtype=wp.vec3),
    scaling: wp.vec3,
    # outputs
    scaled_points: wp.array(dtype=wp.vec3)):
    """Apply scaling only (no rigid transform) — keeps mesh in body-local coords."""
    tid = wp.tid()
    scaled_points[tid] = cw_mul(scaling, source_points[tid])


@wp.kernel
def transform_single_mesh_points(
    # inputs
    robot_body_points: wp.array(dtype=wp.vec3),
    transform: wp.transform,
    scaling: wp.vec3,
    # outputs
    transformed_robot_body_points: wp.array(dtype=wp.vec3)):

    tid = wp.tid()
    # First scale the body points expressed in body-centric coordinate system
    transformed_robot_body_points[tid] = cw_mul(scaling, robot_body_points[tid])

    # Now transform the scaled points
    transformed_robot_body_points[tid] =\
        wp.transform_point(transform, transformed_robot_body_points[tid])

class WorldMeshesModel():
    def __init__(self, batch_size, max_objects_per_env, device,
                 world_filename=None, world_dict=None, world_dt=1.0/60.0,
                 num_dynamic_slots=0):
        """
        Constructor for world object which includes any number of objects, their meshes,
        and pose locations. This data can be used for collision avoidance functions leveraging
        Warp tooling.
        ------------------------------------------
        :param batch_size: batch size of world
        :param max_objects_per_env: int, total allowed mesh objects per env in batch
        :param device: str, targeted device, e.g., 'cuda:0'
        :param world_filename: str, name of the world file
        :param world_dict: dictionary of world objects
        :param world_dt: float, timestep for finite-difference velocity estimation
        :param num_dynamic_slots: int, number of trailing slots reserved for external
            (e.g. Isaac Lab) dynamic assignment by a bridge running a nearest-K working
            set over a larger candidate pool. YAML objects are placed in slots
            ``[0, max_objects_per_env - num_dynamic_slots)``; the bridge owns
            ``[max_objects_per_env - num_dynamic_slots, max_objects_per_env)`` and
            rewrites those slots each step. Default 0 preserves existing behavior.
        """
        self.objects = dict()
        self.device = device
        self.batch_size = batch_size
        self.max_objects_per_env = max_objects_per_env
        self.num_dynamic_slots = num_dynamic_slots
        self.yaml_slot_limit = max_objects_per_env - num_dynamic_slots
        assert self.yaml_slot_limit > 0, \
            f"num_dynamic_slots={num_dynamic_slots} must be < max_objects_per_env={max_objects_per_env}"
        self.geometry_registry = GeometryRegistry(device=device)
        self.mesh_ids = torch.zeros(batch_size, max_objects_per_env, dtype=torch.int64,
                                    device=device)
        self.mesh_indicator = torch.zeros(batch_size, max_objects_per_env, dtype=torch.int64,
                                    device=device)
        # Per-slot rigid transforms: (batch, max_objects, 7) = (px, py, pz, qx, qy, qz, qw)
        # Identity transform: position=(0,0,0), quaternion=(0,0,0,1)
        self.mesh_transforms = torch.zeros(batch_size, max_objects_per_env, 7,
                                           dtype=torch.float32, device=device)
        self.mesh_transforms[:, :, 6] = 1.0  # qw = 1 for identity quaternion

        # Previous frame transforms for velocity estimation
        self.mesh_transforms_prev = self.mesh_transforms.clone()

        # Per-slot velocities: (batch, max_objects, 6) = (vx, vy, vz, wx, wy, wz)
        # Linear velocity (0:3) and angular velocity (3:6) in world frame
        self.mesh_velocities = torch.zeros(batch_size, max_objects_per_env, 6,
                                           dtype=torch.float32, device=device)

        # Per-slot reset-velocity indicator: callers set an entry to 1 on the step
        # where a pose update is a teleport (env reset, slot swap, override) rather
        # than motion. update_velocities() treats prev=curr for those slots so the
        # finite-diff produces zero velocity, then auto-zeroes the indicator.
        self.reset_velocity_indicator = torch.zeros(
            batch_size, max_objects_per_env, dtype=torch.float32, device=device)

        # World timestep for finite-difference velocity estimation
        self.world_dt = world_dt
        self._velocity_initialized = False

        # Mapping: object_name -> list of (env_index, slot_index) pairs
        self._object_slot_map = dict()

        #assert(not (world_filename == None and world_dict == None)),\
        #    "Both world_filename and world_dict cannot be None"
        
        if world_filename is not None:
            self.load_world_from_file(world_filename)
        else:
            self.load_world(world_dict)

    def load_world_from_file(self, world_filename):
        """
        Constructs a world object which includes any number of objects, their meshes,
        and pose locations. This data can be used for collision avoidance functions leveraging
        Warp tooling.
        ------------------------------------------
        :param world_filename: str, name of the world file
        """
        world_path = get_world_path(world_filename)
        with open(world_path, 'r') as file:
            world_dict = yaml.safe_load(file)

        self.load_world(world_dict)

    def load_world(self, world_dict):
        """
        Constructs a world object which includes any number of objects, their meshes,
        and pose locations. This data can be used for collision avoidance functions leveraging
        Warp tooling.
        ------------------------------------------
        :param world_dict: dict, containing information about world
        """

        # Early out if there is no world dict (empty world)
        if not world_dict:
            return

        # Read live occupancy once; runtime additions/removals may have left holes.
        occupancy = self.mesh_indicator[:, :self.yaml_slot_limit].tolist()
        rows: list[int] = []
        slots: list[int] = []
        mesh_ids: list[int] = []
        transforms: list[list[float]] = []
        try:
            for obj_name, obj_data in world_dict.items():
                scale = tuple(float(x) for x in obj_data['scaling'].split())
                geometry_id = self.geometry_registry.register_object_type(
                    obj_data['type'], scale)
                x_form = [float(x) for x in obj_data['transform'].split()]
                object_transform = wp.transform(
                    p=(x_form[0], x_form[1], x_form[2]),
                    q=(x_form[3], x_form[4], x_form[5], x_form[6]))
                env_index = obj_data['env_index']
                mesh = self._register_object(obj_name, geometry_id, object_transform, env_index)
                t = object_transform
                tf7 = [t.p[0], t.p[1], t.p[2], t.q[0], t.q[1], t.q[2], t.q[3]]
                slot_entries = []
                env_indices = range(self.batch_size) if env_index == 'all' else (env_index,)
                for env_i in env_indices:
                    band = occupancy[env_i]
                    try:
                        slot = band.index(0)
                    except ValueError:
                        raise ValueError(
                            f"No free YAML slot for object '{obj_name}' in env {env_i}; "
                            f"yaml_slot_limit={self.yaml_slot_limit} is full. "
                            f"Increase max_objects_per_env or reduce num_dynamic_slots.") from None
                    band[slot] = 1
                    rows.append(env_i)
                    slots.append(slot)
                    mesh_ids.append(mesh.id)
                    transforms.append(tf7)
                    slot_entries.append((env_i, slot))
                self._object_slot_map[obj_name] = slot_entries
        finally:
            # Preserve earlier writes even if a later object or all-env row fails.
            if rows:
                row_indices = torch.tensor(rows, dtype=torch.int64, device=self.device)
                slot_indices = torch.tensor(slots, dtype=torch.int64, device=self.device)
                self.mesh_ids[row_indices, slot_indices] = torch.tensor(
                    mesh_ids, dtype=torch.int64, device=self.device)
                self.mesh_indicator[row_indices, slot_indices] = 1
                self.mesh_transforms[row_indices, slot_indices] = torch.tensor(
                    transforms, dtype=torch.float32, device=self.device)

    def _register_object(
        self, object_name: str, geometry_id: int, object_transform: wp.transform,
        env_index: int | Literal['all'],
    ) -> wp.Mesh:
        """Record a named geometry before claiming slots, including on capacity failure."""
        if object_name in self.objects:
            raise ValueError('Object already exists!')

        object_mesh = self.geometry_registry.get_mesh(geometry_id)
        object_scaling = self.geometry_registry.get_scale(geometry_id)

        # Store per-name metadata. Preserves 'object_mesh' and 'object_scaling' fields
        # that downstream code (visualizer, tests) reads directly.
        self.objects[object_name] = {
            'geometry_id': geometry_id,
            'transform': object_transform,
            'object_mesh': object_mesh,
            'object_scaling': object_scaling,
            'env_index': env_index,
        }
        return object_mesh

    def add_object(self, object_name, geometry_id, object_transform, env_index):
        """
        Adds a named object to the world, bound to a pre-registered geometry.
        ------------------------------------------
        :param object_name: str, unique name for the object
        :param geometry_id: int, handle into this world's GeometryRegistry
        :param object_transform: Warp transform (x,y,z,rx,ry,rz,w) — initial pose
        :param env_index: int, or 'all' to place the object in every env in the batch
        """
        object_mesh = self._register_object(object_name, geometry_id, object_transform, env_index)

        # Extract transform as 7-vector: (px, py, pz, qx, qy, qz, qw)
        t = object_transform
        tf7 = torch.tensor([t.p[0], t.p[1], t.p[2],
                            t.q[0], t.q[1], t.q[2], t.q[3]],
                           dtype=torch.float32, device=self.device)

        slot_entries = []

        # YAML objects occupy the static band [0, yaml_slot_limit); the dynamic
        # band beyond that is reserved for bridge-owned assignment each step.
        def _claim_slot(env_i):
            band = self.mesh_indicator[env_i, :self.yaml_slot_limit]
            free = (band == 0).nonzero(as_tuple=True)[0]
            if free.numel() == 0:
                raise ValueError(
                    f"No free YAML slot for object '{object_name}' in env {env_i}; "
                    f"yaml_slot_limit={self.yaml_slot_limit} is full. "
                    f"Increase max_objects_per_env or reduce num_dynamic_slots.")
            return free[0].item()

        if env_index == 'all':
            free = self.mesh_indicator[:, :self.yaml_slot_limit] == 0
            slots = free.to(torch.int64).argmax(dim=1)
            slots.masked_fill_(~free.any(dim=1), -1)
            # The public name-to-slot map needs host indices; export them once.
            slot_list = slots.tolist()
            first_full = next((i for i, slot in enumerate(slot_list) if slot == -1), self.batch_size)
            rows = torch.arange(first_full, device=self.device)
            selected_slots = slots[:first_full]
            self.mesh_ids[rows, selected_slots] = object_mesh.id
            self.mesh_indicator[rows, selected_slots] = 1
            self.mesh_transforms[rows, selected_slots] = tf7
            # Preserve the scalar loop's writes before its first full-row error.
            if first_full != self.batch_size:
                raise ValueError(
                    f"No free YAML slot for object '{object_name}' in env {first_full}; "
                    f"yaml_slot_limit={self.yaml_slot_limit} is full. "
                    f"Increase max_objects_per_env or reduce num_dynamic_slots.")
            slot_entries = list(enumerate(slot_list))
        else:
            new_mesh_index = _claim_slot(env_index)
            self.mesh_ids[env_index, new_mesh_index] = object_mesh.id
            self.mesh_indicator[env_index, new_mesh_index] = 1
            self.mesh_transforms[env_index, new_mesh_index] = tf7
            slot_entries.append((env_index, new_mesh_index))

        self._object_slot_map[object_name] = slot_entries

    def register_override(self, object_name, env_ids, geometry_id):
        """
        Swap the geometry bound to a YAML-declared named object in selected envs.

        Use case: the YAML declares a nominal ``table`` (geometry + pose) as a
        stand-alone-world fallback. When Isaac Lab provides a per-env table with
        a different mesh (e.g. a USD-sourced geometry), call this to swap the
        slot's mesh_id for the envs Isaac Lab controls. Envs not listed keep the
        YAML mesh.

        Poses are updated separately via ``set_transform`` / ``set_transforms_tensor``
        — this method touches geometry only. The swap is a pose discontinuity at
        the collision layer (old-geometry-pose vs new-geometry-pose), so
        ``reset_velocity_indicator`` is set to 1 for the affected slots, producing
        zero velocity on the next ``update_velocities`` call.

        Call outside any captured CUDA graph (uses fancy indexing). The captured
        collision kernel reads ``mesh_ids`` at fixed address on replay, so the
        swap is visible to subsequent replays without re-capture.
        ------------------------------------------
        :param object_name: str, name of the object (must exist in the YAML slot map)
        :param env_ids: iterable of int env indices to override. Empty iterable is a no-op.
        :param geometry_id: int, handle from this world's GeometryRegistry
        """
        if object_name not in self._object_slot_map:
            raise ValueError(f"Object '{object_name}' not found. "
                             f"Known objects: {list(self._object_slot_map.keys())}")

        env_to_slot = dict(self._object_slot_map[object_name])
        new_mesh_id = self.geometry_registry.get_mesh_id(geometry_id)

        for env_id in env_ids:
            env_id = int(env_id)
            if env_id not in env_to_slot:
                raise ValueError(
                    f"Object '{object_name}' was not placed in env {env_id}; "
                    f"known envs: {sorted(env_to_slot.keys())}")
            slot = env_to_slot[env_id]
            self.mesh_ids[env_id, slot] = new_mesh_id
            self.reset_velocity_indicator[env_id, slot] = 1.0

    def set_transform(self, object_name, env_index, position, quaternion):
        """
        Update the rigid transform of an object in the world.
        Uses in-place copy into a pre-allocated staging tensor to avoid
        allocations — CUDA-graph safe.
        ------------------------------------------
        :param object_name: str, name of the object (as used in add_object / world YAML)
        :param env_index: int or 'all', which batch environment(s) to update
        :param position: tuple/list/tensor of (x, y, z)
        :param quaternion: tuple/list/tensor of (qx, qy, qz, qw)
        """
        if object_name not in self._object_slot_map:
            raise ValueError(f"Object '{object_name}' not found. "
                             f"Known objects: {list(self._object_slot_map.keys())}")

        # Lazy-init a (7,) staging buffer on device
        if not hasattr(self, '_tf_staging'):
            self._tf_staging = torch.zeros(7, dtype=torch.float32, device=self.device)

        self._tf_staging[0] = position[0]
        self._tf_staging[1] = position[1]
        self._tf_staging[2] = position[2]
        self._tf_staging[3] = quaternion[0]
        self._tf_staging[4] = quaternion[1]
        self._tf_staging[5] = quaternion[2]
        self._tf_staging[6] = quaternion[3]

        for ei, slot_idx in self._object_slot_map[object_name]:
            if env_index == 'all' or ei == env_index:
                self.mesh_transforms[ei, slot_idx].copy_(self._tf_staging)

    def set_transforms_tensor(self, object_name, transforms):
        """
        Batch-update transforms for an object across all environments from a GPU tensor.
        Uses in-place copy — CUDA-graph safe, zero allocations.
        ------------------------------------------
        :param object_name: str, name of the object
        :param transforms: (batch_size, 7) tensor on device (px, py, pz, qx, qy, qz, qw)
        """
        if object_name not in self._object_slot_map:
            raise ValueError(f"Object '{object_name}' not found.")

        for ei, slot_idx in self._object_slot_map[object_name]:
            self.mesh_transforms[ei, slot_idx].copy_(transforms[ei])

    def update_velocities(self):
        """
        Estimate per-object linear and angular velocities from finite differences
        of consecutive transforms. Call this once per frame AFTER updating transforms
        via set_transform(). All in-place ops — CUDA-graph safe.

        Reset handling: any slot with ``reset_velocity_indicator[env, slot] == 1.0``
        has its prev-pose synced to the current pose BEFORE the finite-diff, so its
        velocity comes out zero for that frame. The indicator is auto-zeroed on
        consumption (single-frame signal).

        Linear velocity: (pos_new - pos_prev) / dt
        Angular velocity: 2 * (q_new * conj(q_prev)).xyz / dt  (small-angle approx)
        """
        dt = self.world_dt
        if not self._velocity_initialized:
            # First frame: zero velocity, just copy current as prev
            self.mesh_transforms_prev.copy_(self.mesh_transforms)
            self.mesh_velocities.zero_()
            self.reset_velocity_indicator.zero_()
            self._velocity_initialized = True
            return

        # Where indicator=1, sync prev <- curr in-place via lerp. Where indicator=0,
        # prev is unchanged. lerp_(end, weight) = (1-w)*self + w*end, broadcasting
        # (B, S, 1) weight across the 7-vector transform.
        mask = self.reset_velocity_indicator.unsqueeze(-1)
        self.mesh_transforms_prev.lerp_(self.mesh_transforms, mask)

        # Linear velocity from position difference
        pos_new = self.mesh_transforms[:, :, :3]
        pos_prev = self.mesh_transforms_prev[:, :, :3]
        self.mesh_velocities[:, :, :3] = (pos_new - pos_prev) / dt

        # Angular velocity from quaternion difference: ω ≈ 2 * (q_new * conj(q_prev)).xyz / dt
        # q = (qx, qy, qz, qw)
        q_new = self.mesh_transforms[:, :, 3:7]     # (batch, max_obj, 4)
        q_prev = self.mesh_transforms_prev[:, :, 3:7]

        # Conjugate of q_prev: (-x, -y, -z, w)
        q_prev_conj = q_prev.clone()
        q_prev_conj[:, :, :3] = -q_prev_conj[:, :, :3]

        # Quaternion multiply: q_diff = q_new * conj(q_prev)
        # Hamilton product: (a1,b1,c1,d1) * (a2,b2,c2,d2)
        # where a=x, b=y, c=z, d=w
        ax, ay, az, aw = q_new[:,:,0], q_new[:,:,1], q_new[:,:,2], q_new[:,:,3]
        bx, by, bz, bw = q_prev_conj[:,:,0], q_prev_conj[:,:,1], q_prev_conj[:,:,2], q_prev_conj[:,:,3]

        # Result quaternion (x, y, z, w)
        diff_x = aw*bx + ax*bw + ay*bz - az*by
        diff_y = aw*by - ax*bz + ay*bw + az*bx
        diff_z = aw*bz + ax*by - ay*bx + az*bw

        # Angular velocity: ω ≈ 2 * (diff_x, diff_y, diff_z) / dt
        self.mesh_velocities[:, :, 3] = 2.0 * diff_x / dt
        self.mesh_velocities[:, :, 4] = 2.0 * diff_y / dt
        self.mesh_velocities[:, :, 5] = 2.0 * diff_z / dt

        # Save current as previous for next frame
        self.mesh_transforms_prev.copy_(self.mesh_transforms)

        # Consume the indicator — single-frame signal, caller re-writes next step if needed
        self.reset_velocity_indicator.zero_()

    def get_mesh_transforms(self):
        """
        Returns a zero-copy warp view of the per-slot transforms tensor.
        CUDA-graph safe: returns the same memory address across calls.
        ------------------------------------------
        :return: 3D Warp array of float, shape (batch_size, max_objects_per_env, 7)
        """
        return wp.from_torch(self.mesh_transforms)

    def get_mesh_velocities(self):
        """
        Returns a zero-copy warp view of the per-slot velocities tensor.
        CUDA-graph safe: returns the same memory address across calls.
        ------------------------------------------
        :return: 3D Warp array of float, shape (batch_size, max_objects_per_env, 6)
        """
        return wp.from_torch(self.mesh_velocities)

    def get_object_ids(self):
        """
        Returns the mesh reference ids, presence indicators, and per-slot rigid transforms
        for the collection of objects in the world.
        ------------------------------------------
        :return object_ids: 2D Warp array of type uint64, containing Warp mesh references
        :return object_indicator: 2D Warp array of type uint64, indicating the presence
                                  of a Warp mesh in object_ids at corresponding index
                                  0=no mesh, 1=mesh
        :return object_transforms: 2D Warp array of wp.transformf, per-slot transforms
                                   (body-local -> world)
        """
        object_ids = wp.from_torch(self.mesh_ids, dtype=wp.uint64)
        object_indicator = wp.from_torch(self.mesh_indicator, dtype=wp.uint64)
        object_transforms = self.get_mesh_transforms()
        object_velocities = self.get_mesh_velocities()

        return object_ids, object_indicator, object_transforms, object_velocities

    def get_object_scaling(self, object_name):
        """
        Returns the object mesh scaling vector.
        ------------------------------------------
        :return object_scaling: 1D Pytorch tensor of object scaling vector (sx,sy,sz)
        """
        return torch.as_tensor(self.objects[object_name]['object_scaling'], device=self.device)

    def get_object_transform(self, object_name: str, env_index: int | None = None) -> torch.Tensor:
        """
        Return the configured transform, or a live per-environment slot transform.
        ------------------------------------------
        :return object_transform: 1D Pytorch tensor of object transform vector (x,y,z,rx,ry,rz,w).
        """
        if env_index is not None:
            slots = dict(self._object_slot_map[object_name])
            if env_index not in slots:
                raise ValueError(f"Object {object_name!r} was not placed in env {env_index}")
            return self.mesh_transforms[env_index, slots[env_index]]
        return torch.as_tensor(self.objects[object_name]['transform'], device=self.device)

    def get_object_names(self):
        """
        Returns the list of object names in the world.
        ------------------------------------------
        :return object_names: list of str, object names in the world.
        """
        object_names = []
        for object_name, object_data in self.objects.items():
            object_names.append(object_name)
        return object_names
