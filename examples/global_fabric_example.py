# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

# Standard Library
import time
import argparse

# Third party
import torch
import math
import numpy as np

# Fabrics imports
from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.integrator.integrators import DisplacementIntegrator
from fabrics_sim.utils.isaaclab_launcher import (
    add_fabrics_isaaclab_args,
    launch_isaaclab_app,
    physics_cfg_from_args,
    uses_kit_visualizer,
)
from fabrics_sim.utils.fps import FpsMeter
from fabrics_sim.utils.utils import initialize_warp, capture_fabric
from fabrics_sim.visualization.isaaclab_robot_runtime import IsaacLabRobotRuntime
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel

"""
This example demonstrates how to create and use the GlobalFabric with
different robots selected via --robot CLI argument.

It cycles through all three action modes:
    1) "cspace_pos" - all body parts controlled via cspace targets
    2) "arm_pose_other_cspace_pos"   - arms via palm pose, hands via cspace
    3) "arm_pose_other_torque" - arms via palm pose, hands via torque
    3) "torque"     - direct torque commands

Example usage:
python global_fabric_example.py --robot rizon4s_sharpa --batch_size=10 --viz kit --cuda_graph
python global_fabric_example.py --robot kuka_allegro --batch_size=10 --viz kit
"""

# Reduce print precision
torch.set_printoptions(precision=4)

# Parse arguments
parser = argparse.ArgumentParser(description='Global fabric example.')
parser.add_argument('--robot', type=str, required=True,
                    help='Robot config name (e.g. rizon4s_sharpa, kuka_allegro)')
parser.add_argument('--batch_size', '--num_envs', dest='batch_size', type=int, required=True, help='Number of cloned envs / fabric batch size.')
parser.add_argument('--measure_fps', action='store_true',
                    help='Report end-to-end control-loop throughput.')
parser.add_argument('--vis_col_spheres', action='store_true',
                    help='True to visualize collision spheres of robot.')
parser.add_argument('--cuda_graph', action='store_true',
                    help='True to enable graph capture of fabric.')
parser.add_argument('--hold', action='store_true',
                    help='Hold initial configuration (no mode cycling or target sampling).')
parser.add_argument('--pose_updown', action='store_true',
                    help='Pose-only mode: palm targets oscillate up and down.')
parser.add_argument('--dynamic_walls', action='store_true',
                    help='Animate walls with sine waves (demonstrates dynamic obstacles).')
parser.add_argument('--empty_world', action='store_true',
                    help='Skip the per-robot _boxes world and construct an '
                         'empty WorldMeshesModel (no obstacles).')
parser.add_argument('--decimation', type=int, default=1,
                    help='Integration decimation D. Divides every attractor '
                         'velocity cap by D via fabric.rescale_velocity_max(D) '
                         'so that the fabric velocity, once scaled by D before '
                         'transmission to a downstream PD controller, stays '
                         'within the intended cap.')
add_fabrics_isaaclab_args(parser)
args = parser.parse_args()

# Settings
robot_config = args.robot + ".yaml"
use_viz = uses_kit_visualizer(args)
physics_cfg = physics_cfg_from_args(args)
render_spheres = args.vis_col_spheres
cuda_graph = args.cuda_graph
batch_size = args.batch_size
hold_config = args.hold
pose_updown = args.pose_updown

# Declare device for fabric
device_int = 0
device = 'cuda:' + str(device_int)

# Set the warp cache directory based on device int
initialize_warp(str(device_int))

# Boot Isaac Lab before the fabric's pxr import: Newton add_usd loads pxr at
# module level, and if that precedes Kit, omni.usd.libs collides with it and
# crashes ("free(): invalid pointer"). Reused by the visualizer.
simulation_app = None
if use_viz:
    simulation_app = launch_isaaclab_app(args)

# Control rate and time settings
control_rate = 60.
timestep = 1. / control_rate
total_time = 80.

# ---------------------------------------------------------------------------
# World model (for collision avoidance with environment objects)
# ---------------------------------------------------------------------------
# Use a world file matching the robot if it exists, otherwise use a default.
#
# `num_dynamic_slots=0` (the default) puts all YAML-declared objects in slots
# [0, max_objects_per_env). To wire an Isaac Lab bridge on top, pass e.g.
# `num_dynamic_slots=5` and the bridge will own the trailing 5 slots for its
# nearest-K candidate output — see src/fabrics_sim/integration/isaac_lab.py.
max_objects_per_env = 20
if args.empty_world:
    print('--empty_world set: constructing empty WorldMeshesModel.')
    world_model = WorldMeshesModel(batch_size=batch_size,
                                   max_objects_per_env=max_objects_per_env,
                                   device=device,
                                   world_filename=None)
else:
    world_filename = args.robot + '_boxes'
    try:
        world_model = WorldMeshesModel(batch_size=batch_size,
                                       max_objects_per_env=max_objects_per_env,
                                       device=device,
                                       world_filename=world_filename)
    except Exception:
        print(f'World file {world_filename} not found, creating empty world.')
        world_model = WorldMeshesModel(batch_size=batch_size,
                                       max_objects_per_env=max_objects_per_env,
                                       device=device,
                                       world_filename=None)

object_ids, object_indicator, object_transforms, object_velocities = world_model.get_object_ids()

# ---------------------------------------------------------------------------
# Dynamic walls setup: store initial poses for sine-wave animation
# ---------------------------------------------------------------------------
import math as _math

# Wall animation config: (object_name, axis_index, amplitude, period)
# axis_index: 0=X, 1=Y, 2=Z
_wall_animations = {
    'left_wall':  (1, 0.15, 5.0),   # Y axis, +-15cm, 5s period
    'right_wall': (1, -0.15, 5.0),  # Y axis, opposite phase
    'back_wall':  (0, -0.12, 6.0),  # X axis, +-12cm, 6s period
    'top_wall':   (2, -0.10, 7.0),  # Z axis, +-10cm, 7s period
}

_wall_initial_poses = {}
if args.dynamic_walls:
    for wname in _wall_animations:
        if wname in world_model.objects:
            t = world_model.objects[wname]['transform']
            _wall_initial_poses[wname] = {
                'pos': [t.p[0], t.p[1], t.p[2]],
                'quat': [t.q[0], t.q[1], t.q[2], t.q[3]],
            }
    print(f'Dynamic walls enabled: {list(_wall_initial_poses.keys())}')

# ---------------------------------------------------------------------------
# Create fabric
# ---------------------------------------------------------------------------
print(f'Creating unified fabric for robot: {args.robot}')
fabric = GlobalFabric(robot_config, batch_size, device, timestep,
                       graph_capturable=cuda_graph)
num_joints = fabric.num_joints

# Rescale speed-control caps for decimated integration. Must be called once,
# after construction and before stepping / graph capture (it also rescales any
# already-materialized limiter buffers in place, so it stays graph-capture safe).
if args.decimation != 1:
    fabric.rescale_velocity_max(args.decimation)

# Create integrator for the fabric dynamics
integrator = DisplacementIntegrator(fabric)

# ---------------------------------------------------------------------------
# Initial joint state
# ---------------------------------------------------------------------------
q = fabric.default_config.clone().contiguous()
qd = torch.zeros(batch_size, num_joints, device=device)
qdd = torch.zeros(batch_size, num_joints, device=device)

# ---------------------------------------------------------------------------
# PCA eigenvectors for Allegro hand (used when --robot kuka_allegro)
# These 5 principal axes capture the dominant hand motion patterns.
# PCA coefficients are sampled within [pca_mins, pca_maxs] and multiplied
# by the eigenvectors (transposed) to produce 16 joint angle targets.
# ---------------------------------------------------------------------------
pca_eigenvectors = None
pca_mins = None
pca_maxs = None
if args.robot == "kuka_allegro":
    # 5 principal axes x 16 hand joints
    pca_eigenvectors = torch.tensor(
        [[-3.8872e-02,  3.7917e-01,  4.4703e-01,  7.1016e-03,  2.1159e-03,
           3.2014e-01,  4.4660e-01,  5.2108e-02,  5.6869e-05,  2.9845e-01,
           3.8575e-01,  7.5774e-03, -1.4790e-02,  9.8163e-02,  4.3551e-02,
           3.1699e-01],
         [-5.1148e-02, -1.3007e-01,  5.7727e-02,  5.7914e-01,  1.0156e-02,
          -1.8469e-01,  5.3809e-02,  5.4888e-01,  1.3351e-04, -1.7747e-01,
           2.7809e-02,  4.8187e-01,  2.9753e-02,  2.6149e-02,  6.6994e-02,
           1.8117e-01],
         [-5.7137e-02, -3.4707e-01,  3.3365e-01, -1.8029e-01, -4.3560e-02,
          -4.7666e-01,  3.2517e-01, -1.5208e-01, -5.9691e-05, -4.5790e-01,
           3.6536e-01, -1.3916e-01,  2.3925e-03,  3.7238e-02, -1.0124e-01,
          -1.7442e-02],
         [ 2.2795e-02, -3.4090e-02,  3.4366e-02, -2.6531e-02,  2.3471e-02,
           4.6123e-02,  9.8059e-02, -1.2619e-03, -1.6452e-04, -1.3741e-02,
           1.3813e-01,  2.8677e-02,  2.2661e-01, -5.9911e-01,  7.0257e-01,
          -2.4525e-01],
         [-4.4911e-02, -4.7156e-01,  9.3124e-02,  2.3135e-01, -2.4607e-03,
           9.5564e-02,  1.2470e-01,  3.6613e-02,  1.3821e-04,  4.6072e-01,
           9.9315e-02, -8.1080e-02, -4.7617e-01, -2.7734e-01, -2.3989e-01,
          -3.1222e-01]], device=device)
    pca_mins = torch.tensor([0.2475, -0.3286, -0.7238, -0.0192, -0.5532], device=device)
    pca_maxs = torch.tensor([3.8336,  3.0025,  0.8977,  1.0243,  0.0629], device=device)


    # Thumb abduction offset: the PCA was computed around a pose where
    # thumb_joint_0 ≈ 1.57 rad. Without this offset the thumb stays flat.
    pca_offset = torch.zeros(16, device=device)
    pca_offset[12] = 1.57  # thumb_joint_0


def sample_hand_targets_from_pca(batch_size):
    """Sample random PCA coefficients and reconstruct Allegro hand joint targets."""
    coeffs = pca_mins + (pca_maxs - pca_mins) * torch.rand(batch_size, 5, device=device)
    return pca_offset + coeffs @ pca_eigenvectors


# ---------------------------------------------------------------------------
# Pre-allocate targets (in-place ops for cuda graph compatibility)
# ---------------------------------------------------------------------------
# Build targets dict with pre-allocated tensors for each body part
targets = {}

for bp in fabric.arm_parts:
    name = bp['name']
    n_arm = len(bp['joint_indices'])
    # Arm cspace target
    targets[name + "_cspace"] = fabric.default_config[:, bp['joint_indices']].clone()
    # Palm pose target: (x, y, z, euler_z, euler_y, euler_x)
    targets[name + "_pose"] = torch.zeros(batch_size, 6, device=device)

for bp in fabric.cspace_parts:
    name = bp['name']
    n_joints = len(bp['joint_indices'])
    # Initialize all cspace targets (hand included) to the default config.
    # Random within-joint-limit sampling happens inside the main loop's
    # target_generate block. PCA helpers are still defined above but
    # intentionally not used here.
    targets[name + "_cspace"] = fabric.default_config[:, bp['joint_indices']].clone()

# Torque (full joint space)
targets["torque"] = torch.zeros(batch_size, num_joints, device=device)

# Starting action mode
action_mode = "cspace_pos"

# Joint limits for uniform sampling
all_lower = fabric.lower_joint_limits()
all_upper = fabric.upper_joint_limits()

# Get body sphere radii and initial positions
body_sphere_radii = fabric.get_sphere_radii()
sphere_position, _ = fabric.get_taskmap("body_points")(q.detach(), None)

# ---------------------------------------------------------------------------
# Compute initial palm poses for pose mode targets
# ---------------------------------------------------------------------------
init_palm_poses = {}
with torch.no_grad():
    for bp in fabric.arm_parts:
        name = bp['name']
        pose = fabric.get_palm_pose(q.detach(), "euler_zyx", arm_name=name)
        init_palm_poses[name] = pose.clone()
        targets[name + "_pose"].copy_(pose)

# Determine x-axis sign from initial palm pose (kuka is negative-x, rizon is positive-x)
first_arm = fabric.arm_parts[0]['name']
x_sign = 1.0 if init_palm_poses[first_arm][0, 0].item() > 0 else -1.0

# ---------------------------------------------------------------------------
# Sphere repulsion weights (for selective collision avoidance)
# ---------------------------------------------------------------------------
sphere_weights = fabric.create_sphere_repulsion_weights()  # all ones

# Find hand body part indices for selective disabling
hand_sphere_indices = []
for bp_name in fabric.get_body_part_names():
    bp = fabric.get_body_part(bp_name)
    if bp['type'] == 'hand':
        hand_sphere_indices.extend(fabric.get_sphere_indices_for_body_part(bp_name))

# Common inputs dict for set_features
common_inputs = {
    'batched_cspace_position': q.detach(),
    'batched_cspace_velocity': qd.detach(),
    'object_ids': object_ids,
    'object_indicator': object_indicator,
    'object_transforms': object_transforms,
    'object_velocities': object_velocities,
    'sphere_repulsion_weights': sphere_weights,
}

# ---------------------------------------------------------------------------
# Visualizer
# ---------------------------------------------------------------------------
robot_visualizer = None
if use_viz:
    robot_cfg = fabric._robot_config
    robot_dir_name = robot_cfg.get('viz_robot_dir_name', robot_cfg['robot_dir_name'])
    robot_name = robot_cfg.get('viz_robot_name', robot_cfg['robot_name'])
    vertical_offset = 0.
    if render_spheres:
        robot_visualizer = IsaacLabRobotRuntime(
            robot_dir_name, robot_name, batch_size, device,
            world_model, vertical_offset, fabric.full_joint_names,
            simulation_app=simulation_app, physics_cfg=physics_cfg,
            asset_tree=robot_cfg['asset_tree'], viewer_enabled=True, mode="kinematics",
            sphere_radii=body_sphere_radii)
    else:
        robot_visualizer = IsaacLabRobotRuntime(
            robot_dir_name, robot_name, batch_size, device,
            world_model, vertical_offset, fabric.full_joint_names,
            simulation_app=simulation_app, physics_cfg=physics_cfg,
            asset_tree=robot_cfg['asset_tree'], viewer_enabled=True, mode="kinematics")

    # Add coordinate frame axes for target and current palm poses
    if len(fabric.arm_parts) > 0:
        robot_visualizer.add_coordinate_frames(num_frames_per_robot=2)

# ---------------------------------------------------------------------------
# Graph capture
# ---------------------------------------------------------------------------
g = None
q_new = None
qd_new = None
qdd_new = None
if cuda_graph:
    fabric.set_action_mode(action_mode)
    graph_inputs = {
        'targets': targets,
        'common_inputs': common_inputs,
    }
    g, q_new, qd_new, qdd_new = capture_fabric(
        fabric, q, qd, qdd, timestep, integrator, graph_inputs, device)

print('Fabric constructed')

# ---------------------------------------------------------------------------
# Action mode schedule
# ---------------------------------------------------------------------------
mode_duration = 10.  # seconds per mode
modes = ["cspace_pos", "arm_pose_other_cspace_pos", "arm_pose_other_torque", "torque"]
num_steps_per_mode = int(control_rate * mode_duration)

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
start = time.time()
fps_meter = FpsMeter(args.measure_fps, "global_fabric", batch_size)
min_joint_lim_ever = float('inf')
min_col_dist_ever = float('inf')
for i in range(int(control_rate * total_time)):
    if robot_visualizer is not None and robot_visualizer.should_exit():
        break
    if hold_config:
        # Hold mode: cycle through all four action modes (cspace_pos,
        # arm_pose_other_cspace_pos, arm_pose_other_torque, torque) but
        # only the hand joints receive new actions. Arms/base/etc keep the
        # initial targets set up at startup (cspace = default config,
        # palm_pose = init_palm), so they stay still while the fingers
        # exercise the corresponding mode's action format.
        #
        # Caveat: in "torque" mode, arms/etc get zero torque — there's no
        # attractor pulling them home in that mode, so they may drift
        # slightly under fabric damping. cspace_pos, arm_pose_other_cspace_pos,
        # and arm_pose_other_torque all anchor the arm explicitly.
        mode_index = (i // num_steps_per_mode) % len(modes)
        current_mode = modes[mode_index]
        steps_in_mode = i % num_steps_per_mode
        sphere_weights[:, :] = 1.0

        # Resample hand action every 2 sim s, in the format the current
        # mode expects on the hand-joint side.
        if (steps_in_mode % int(2 * control_rate)) == 0:
            if current_mode in ("cspace_pos", "arm_pose_other_cspace_pos"):
                # Hand cspace: random within joint limits (no PCA — the
                # PCA helpers above are kept but intentionally unused).
                for bp in fabric.cspace_parts:
                    if bp['type'] != 'hand':
                        continue
                    indices = bp['joint_indices']
                    lo = all_lower[indices]
                    hi = all_upper[indices]
                    targets[bp['name'] + "_cspace"].copy_(
                        lo + (hi - lo) * torch.rand(
                            batch_size, len(indices), device=device))
            elif current_mode in ("arm_pose_other_torque", "torque"):
                # Random ±peak torque on the hand joints only; all other
                # joints get zero torque (which is a no-op for arm-pose
                # modes since arm is controlled by palm pose, but matters
                # for the "torque" mode where arm/etc would otherwise be
                # uncontrolled).
                torque = torch.zeros(batch_size, num_joints, device=device)
                for bp in fabric.cspace_parts:
                    if bp['type'] != 'hand':
                        continue
                    indices = bp['joint_indices']
                    peak = bp['peak_torque']
                    signs = 2 * torch.randint(
                        0, 2, (batch_size, len(indices)), device=device) - 1
                    torque[:, indices] = peak * signs.float()
                targets["torque"].copy_(torque)

        target_generate = False  # skip the non-hold elif chain below
    else:
        mode_index = (i // num_steps_per_mode) % len(modes)
        current_mode = modes[mode_index]
        steps_in_mode = i % num_steps_per_mode

        # --- Update sphere weights and handle transition ---
        sim_time = i * timestep
        if sim_time < 40.0:
            # Phase 1: partial hand repulsion
            sphere_weights[:, hand_sphere_indices] = 0.
        elif sim_time < 43.0:
            # Phase 2: return to default config with hand repulsion still off
            sphere_weights[:, hand_sphere_indices] = 0.0
            current_mode = "cspace_pos"
            if i == int(40.0 * control_rate):
                print('\n*** Returning to default config (hand repulsion still OFF) ***\n')
                for bp in fabric.arm_parts:
                    targets[bp['name'] + "_cspace"].copy_(
                        fabric.default_config[:, bp['joint_indices']])
                for bp in fabric.cspace_parts:
                    targets[bp['name'] + "_cspace"].copy_(
                        fabric.default_config[:, bp['joint_indices']])
                targets["torque"].zero_()
        else:
            # Phase 3: hand repulsion on, resume normal mode cycling
            if i == int(43.0 * control_rate):
                print('\n*** Hand collision avoidance ENABLED ***\n')
            sphere_weights[:, hand_sphere_indices] = 1.0

        # --- Generate targets every 2 seconds ---
        if sim_time < 40.0 or sim_time >= 43.0:
            target_generate = steps_in_mode % int(2 * control_rate) == 0
        else:
            target_generate = False  # hold default config targets during transition

    if target_generate:

        if current_mode == "cspace_pos":
            target_cycle = (steps_in_mode // int(2 * control_rate)) % 2
            if target_cycle == 0:
                # Random cspace targets within joint limits
                for bp in fabric.arm_parts:
                    indices = bp['joint_indices']
                    lo = all_lower[indices]
                    hi = all_upper[indices]
                    targets[bp['name'] + "_cspace"].copy_(
                        lo + (hi - lo) * torch.rand(
                            batch_size, len(indices), device=device))
                for bp in fabric.cspace_parts:
                    indices = bp['joint_indices']
                    lo = all_lower[indices]
                    hi = all_upper[indices]
                    targets[bp['name'] + "_cspace"].copy_(
                        lo + (hi - lo) * torch.rand(
                            batch_size, len(indices), device=device))
            else:
                # Return to default config
                for bp in fabric.arm_parts:
                    targets[bp['name'] + "_cspace"].copy_(
                        fabric.default_config[:, bp['joint_indices']])
                for bp in fabric.cspace_parts:
                    targets[bp['name'] + "_cspace"].copy_(
                        fabric.default_config[:, bp['joint_indices']])
            targets["torque"].zero_()

        elif current_mode == "arm_pose_other_cspace_pos":
            # Random palm pose targets
            for bp in fabric.arm_parts:
                name = bp['name']
                palm_target = init_palm_poses[name].clone()
                palm_target[:, 0] = x_sign * torch.rand(batch_size, device=device)
                palm_target[:, 1] = 1.5 * torch.rand(batch_size, device=device) - 0.75
                palm_target[:, 2] = torch.rand(batch_size, device=device)
                palm_target[:, 3:] = init_palm_poses[name][:, 3:] + \
                    np.pi / 2 * (2 * torch.rand(batch_size, 3, device=device) - 1)
                targets[name + "_pose"].copy_(palm_target)
            # Random hand/other cspace targets within joint limits
            for bp in fabric.cspace_parts:
                indices = bp['joint_indices']
                lo = all_lower[indices]
                hi = all_upper[indices]
                targets[bp['name'] + "_cspace"].copy_(
                    lo + (hi - lo) * torch.rand(batch_size, len(indices), device=device))
            targets["torque"].zero_()

        elif current_mode == "arm_pose_other_torque":
            # Random palm pose targets
            for bp in fabric.arm_parts:
                name = bp['name']
                palm_target = init_palm_poses[name].clone()
                palm_target[:, 0] = x_sign * torch.rand(batch_size, device=device)
                palm_target[:, 1] = 1.5 * torch.rand(batch_size, device=device) - 0.75
                palm_target[:, 2] = torch.rand(batch_size, device=device)
                palm_target[:, 3:] = init_palm_poses[name][:, 3:] + \
                    np.pi / 2 * (2 * torch.rand(batch_size, 3, device=device) - 1)
                targets[name + "_pose"].copy_(palm_target)
            # Random torques on hand joints: +peak or -peak per joint
            torque = torch.zeros(batch_size, num_joints, device=device)
            for bp in fabric.cspace_parts:
                indices = bp['joint_indices']
                peak = bp['peak_torque']
                signs = 2 * torch.randint(0, 2, (batch_size, len(indices)), device=device) - 1
                torque[:, indices] = peak * signs.float()
            targets["torque"].copy_(torque)

        elif current_mode == "torque":
            # Random torque signal: +peak or -peak per joint (no zeros)
            torque = torch.zeros(batch_size, num_joints, device=device)
            for bp in fabric.body_parts:
                indices = bp['joint_indices']
                peak = bp['peak_torque']
                signs = 2 * torch.randint(0, 2, (batch_size, len(indices)), device=device) - 1
                torque[:, indices] = peak * signs.float()
            targets["torque"].copy_(torque)

    # Save off current joint states for rendering
    q_prev = q.detach()
    qd_prev = qd.detach()

    # --- Animate dynamic walls ---
    # set_transform() modifies mesh_transforms tensor in-place, so the warp
    # view captured in common_inputs/object_transforms stays valid — no
    # re-allocation needed, fully CUDA-graph compatible.
    #
    # Smooth sine-wave motion like this does NOT need reset_velocity_indicator
    # — consecutive poses differ by a small delta, and the finite-diff in
    # update_velocities() produces the correct linear velocity used by the
    # repulsion kernel. Write `world_model.reset_velocity_indicator[env, slot] = 1`
    # only when the pose is a true teleport (env reset, object spawn, geometry
    # swap); update_velocities() then lerps prev→curr and outputs zero velocity
    # for that slot this frame, auto-zeroing the indicator on consumption.
    if args.dynamic_walls and _wall_initial_poses:
        sim_time = i * timestep
        for wname, (axis, amp, period) in _wall_animations.items():
            if wname not in _wall_initial_poses:
                continue
            init = _wall_initial_poses[wname]
            pos = list(init['pos'])
            pos[axis] += amp * _math.sin(2.0 * _math.pi * sim_time / period)
            world_model.set_transform(wname, 'all',
                                      position=pos, quaternion=init['quat'])
        world_model.update_velocities()

    # --- Step the fabric forward ---
    fabric.set_action_mode(current_mode)

    if cuda_graph:
        for k in range(args.decimation):
            g.replay()
            q.copy_(q_new)
            qd.copy_(qd_new)
            qdd.copy_(qdd_new)
    else:
        fabric.set_features(
            targets,
            batched_cspace_position=q.detach(),
            batched_cspace_velocity=qd.detach(),
            object_ids=object_ids,
            object_indicator=object_indicator,
            object_transforms=object_transforms,
            object_velocities=object_velocities,
            sphere_repulsion_weights=sphere_weights)

        q, qd, qdd = integrator.step(q.detach(), qd.detach(), qdd.detach(), timestep)

    # --- Render ---
    if use_viz and (i % 4 == 0):
        if render_spheres:
            sphere_position = fabric.get_taskmap_position("body_points").detach()
            sphere_position = sphere_position.reshape(
                batch_size * len(body_sphere_radii), -1)
        else:
            sphere_position = None

        # Show coordinate frames only in pose mode. Pose targets and palm
        # readings live in the arm's declared `pose_target_frame` (which may
        # move with the robot — e.g. a mobile base's chassis frame), so we compose
        # both into world-frame 4x4 transforms before handing them to the
        # visualizer, which interprets pose inputs as world-frame.
        viz_target_pose = None
        viz_current_pose = None
        if current_mode in ("arm_pose_other_cspace_pos", "arm_pose_other_torque") and len(fabric.arm_parts) > 0:
            first_arm = fabric.arm_parts[0]['name']
            with torch.no_grad():
                viz_target_pose = fabric.transform_pose_target_to_world_transform(
                    targets[first_arm + "_pose"], q_prev, arm_name=first_arm)
                current_pose_ref = fabric.get_palm_pose(
                    q_prev, "euler_zyx", arm_name=first_arm)
                viz_current_pose = fabric.transform_pose_target_to_world_transform(
                    current_pose_ref, q_prev, arm_name=first_arm)
        else:
            robot_visualizer.hide_coordinate_frames()

        # Update visual cuboid positions for dynamic walls
        if args.dynamic_walls and _wall_initial_poses and hasattr(robot_visualizer, 'object_handles'):
            obj_names = world_model.get_object_names()
            for bi in range(batch_size):
                for ji, oname in enumerate(obj_names):
                    if oname in _wall_initial_poses and ji < len(robot_visualizer.object_handles[bi]):
                        slots = world_model._object_slot_map[oname]
                        # Find slot for this env
                        for ei, si in slots:
                            if ei == bi:
                                tf7 = world_model.mesh_transforms[bi, si]
                                pos = tf7[:3] + robot_visualizer.robot_base_positions[bi]
                                robot_visualizer.object_handles[bi][ji].set_world_pose(
                                    position=pos, orientation=tf7[3:7])
                                break

        # Get per-sphere signed distances for color coding
        sphere_dists = fabric.base_fabric_repulsion.signed_distance if render_spheres else None

        robot_visualizer.render(
            fabric.expand_q(q_prev),
            torch.zeros_like(fabric.expand_q(qd_prev)),
            sphere_position,
            target_pose=viz_target_pose,
            current_pose=viz_current_pose,
            signed_distances=sphere_dists)

    # --- Print status ---
    # The JL taskmaps return normalized (limit - q)/range; scale back to real
    # joint-space units (rad or m, depending on the joint) for reporting.
    joint_range = all_upper - all_lower
    dist_to_upper_limit = fabric.get_taskmap_position("upper_joint_limit") * joint_range
    dist_to_lower_limit = fabric.get_taskmap_position("lower_joint_limit") * joint_range
    collision = fabric.collision_status.max().item()
    cur_joint_lim = min(dist_to_upper_limit.min().item(), dist_to_lower_limit.min().item())
    min_joint_lim_ever = min(min_joint_lim_ever, cur_joint_lim)
    # Exclude deactivated spheres from min distance calculation
    signed_dists = fabric.base_fabric_repulsion.signed_distance
    active_mask = sphere_weights > 0.0
    if active_mask.any():
        cur_col_dist = signed_dists[active_mask].min().item()
    else:
        cur_col_dist = float('inf')
    min_col_dist_ever = min(min_col_dist_ever, cur_col_dist)

    print('time', '%.2f' % (i * timestep),
          'wallclock', '%.2f' % (time.time() - start),
          'mode', current_mode,
          'joint_lim', '%.3f' % cur_joint_lim,
          'min_joint_lim_ever', '%.3f' % min_joint_lim_ever,
          'collision', collision,
          'min_dist', '%.3f' % cur_col_dist,
          'min_col_dist_ever', '%.3f' % min_col_dist_ever)

    # --- Real-time pacing ---
    expected_time = (i + 1) * timestep
    elapsed = time.time() - start
    if elapsed < expected_time:
        time.sleep(expected_time - elapsed)
    fps_meter.tick()

fps_meter.report()

# Destroy visualizer
if use_viz:
    print('Destroying visualizer')
    robot_visualizer.close()

print('Done')
