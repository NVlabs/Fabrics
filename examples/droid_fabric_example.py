# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

# Standard Library
import time
import argparse
import math as _math

# Third party
import torch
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
Drives the Droid (Franka Panda 7-DOF arm + fixed Robotiq 2F-85 gripper) with
GlobalFabric, cycling through all four action modes:

    1) "cspace_pos"                  - all joints via cspace targets
    2) "arm_pose_other_cspace_pos"   - arm via gripper pose
    3) "arm_pose_other_torque"       - arm via gripper pose
    4) "torque"                      - direct torque on all joints

The Droid has no actuated finger joints (Robotiq gripper is fixed in URDF), so
all four modes drive the same 7 arm DOFs — modes 2 and 3 are equivalent here,
and there is no finger-position override loop like in franka_fabric_example.

Example usage:
    python droid_fabric_example.py --batch_size 4 --viz kit --cuda_graph
    python droid_fabric_example.py --batch_size 16 --vis_col_spheres --dynamic_walls
"""

torch.set_printoptions(precision=4)

parser = argparse.ArgumentParser(description='Droid GlobalFabric example.')
parser.add_argument('--batch_size', '--num_envs', dest='batch_size', type=int, required=True, help='Number of cloned envs / fabric batch size.')
parser.add_argument('--measure_fps', action='store_true',
                    help='Report end-to-end control-loop throughput.')
parser.add_argument('--vis_col_spheres', action='store_true',
                    help='True to visualize collision spheres of robot.')
parser.add_argument('--cuda_graph', action='store_true',
                    help='True to enable graph capture of fabric.')
parser.add_argument('--hold', action='store_true',
                    help='Hold initial configuration (no mode cycling or target sampling).')
parser.add_argument('--dynamic_walls', action='store_true',
                    help='Animate walls with sine waves (demonstrates dynamic obstacles).')
parser.add_argument('--empty_world', action='store_true',
                    help='Skip the droid_boxes world and construct an empty '
                         'WorldMeshesModel (no obstacles).')
add_fabrics_isaaclab_args(parser)
args = parser.parse_args()

robot_config = "droid.yaml"
use_viz = uses_kit_visualizer(args)
physics_cfg = physics_cfg_from_args(args)
render_spheres = args.vis_col_spheres
cuda_graph = args.cuda_graph
batch_size = args.batch_size
hold_config = args.hold

device_int = 0
device = 'cuda:' + str(device_int)
initialize_warp(str(device_int))

# Boot Isaac Lab before the fabric's pxr import: Newton add_usd loads pxr at
# module level, and if that precedes Kit, omni.usd.libs collides with it and
# crashes ("free(): invalid pointer"). Reused by the visualizer.
simulation_app = None
if use_viz:
    simulation_app = launch_isaaclab_app(args)

control_rate = 60.
timestep = 1. / control_rate
total_time = 40.

# ---------------------------------------------------------------------------
# World model
# ---------------------------------------------------------------------------
max_objects_per_env = 20
if args.empty_world:
    print('--empty_world set: constructing empty WorldMeshesModel.')
    world_model = WorldMeshesModel(batch_size=batch_size,
                                   max_objects_per_env=max_objects_per_env,
                                   device=device,
                                   world_filename=None)
else:
    world_filename = 'droid_boxes'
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
# Dynamic walls setup
# ---------------------------------------------------------------------------
_wall_animations = {
    'left_wall':  (1, 0.15, 5.0),
    'right_wall': (1, -0.15, 5.0),
    'back_wall':  (0, -0.12, 6.0),
    'top_wall':   (2, -0.10, 7.0),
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
print('Creating Droid GlobalFabric')
fabric = GlobalFabric(robot_config, batch_size, device, timestep,
                      graph_capturable=cuda_graph)
num_joints = fabric.num_joints

integrator = DisplacementIntegrator(fabric)

# Initial joint state
q = fabric.default_config.clone().contiguous()
qd = torch.zeros(batch_size, num_joints, device=device)
qdd = torch.zeros(batch_size, num_joints, device=device)

# ---------------------------------------------------------------------------
# Pre-allocate targets
# ---------------------------------------------------------------------------
targets = {}
for bp in fabric.arm_parts:
    name = bp['name']
    targets[name + "_cspace"] = fabric.default_config[:, bp['joint_indices']].clone()
    targets[name + "_pose"] = torch.zeros(batch_size, 6, device=device)
for bp in fabric.cspace_parts:
    name = bp['name']
    targets[name + "_cspace"] = fabric.default_config[:, bp['joint_indices']].clone()
targets["torque"] = torch.zeros(batch_size, num_joints, device=device)

action_mode = "cspace_pos"

all_lower = fabric.lower_joint_limits()
all_upper = fabric.upper_joint_limits()

# Cache the gripper master joint limits (per cspace part) for the
# min↔max alternation target pattern in the main loop.
gripper_lo = {bp['name']: all_lower[bp['joint_indices']]
              for bp in fabric.cspace_parts}
gripper_hi = {bp['name']: all_upper[bp['joint_indices']]
              for bp in fabric.cspace_parts}
GRIPPER_TOGGLE_PERIOD = 2.0  # seconds per state (so full cycle = 4 s)

body_sphere_radii = fabric.get_sphere_radii()
sphere_position, _ = fabric.get_taskmap("body_points")(q.detach(), None)

# Initial gripper pose target = current gripper pose at default config
init_palm_poses = {}
with torch.no_grad():
    for bp in fabric.arm_parts:
        name = bp['name']
        pose = fabric.get_palm_pose(q.detach(), "euler_zyx", arm_name=name)
        init_palm_poses[name] = pose.clone()
        targets[name + "_pose"].copy_(pose)

first_arm = fabric.arm_parts[0]['name']
x_sign = 1.0 if init_palm_poses[first_arm][0, 0].item() > 0 else -1.0

sphere_weights = fabric.create_sphere_repulsion_weights()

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
    vertical_offset = 0.0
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

    if len(fabric.arm_parts) > 0:
        robot_visualizer.add_coordinate_frames(num_frames_per_robot=2)

# ---------------------------------------------------------------------------
# Graph capture
# ---------------------------------------------------------------------------
g = None
q_new = qd_new = qdd_new = None
if cuda_graph:
    fabric.set_action_mode(action_mode)
    graph_inputs = {'targets': targets, 'common_inputs': common_inputs}
    g, q_new, qd_new, qdd_new = capture_fabric(
        fabric, q, qd, qdd, timestep, integrator, graph_inputs, device)

print('Fabric constructed')

# ---------------------------------------------------------------------------
# Action mode schedule
# ---------------------------------------------------------------------------
mode_duration = 10.
modes = ["cspace_pos", "arm_pose_other_cspace_pos",
         "arm_pose_other_torque", "torque"]
num_steps_per_mode = int(control_rate * mode_duration)

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
start = time.time()
fps_meter = FpsMeter(args.measure_fps, "droid_fabric", batch_size)
min_joint_lim_ever = float('inf')
min_col_dist_ever = float('inf')

for i in range(int(control_rate * total_time)):
    if robot_visualizer is not None and robot_visualizer.should_exit():
        break
    if hold_config:
        # Hold mode: stay in cspace_pos with the default config target.
        current_mode = "cspace_pos"
        steps_in_mode = i % num_steps_per_mode
        sphere_weights[:, :] = 1.0
        target_generate = False
    else:
        mode_index = (i // num_steps_per_mode) % len(modes)
        current_mode = modes[mode_index]
        steps_in_mode = i % num_steps_per_mode

        sphere_weights[:, :] = 1.0

        target_generate = steps_in_mode % int(2 * control_rate) == 0

    if hold_config:
        # --hold dedicates the example to gripper inspection: arm sits at
        # its initialized default-config target (never updated below), and
        # the gripper master cycles through a 4-state pattern:
        #     open  →  fully closed  →  open  →  halfway closed  →  (repeat)
        # Each state is held for GRIPPER_TOGGLE_PERIOD seconds (total
        # cycle = 4 × GRIPPER_TOGGLE_PERIOD). The "open" rest between each
        # closing target gives the fabric a clean step-response sample.
        sim_t = i * timestep
        phase = int(sim_t // GRIPPER_TOGGLE_PERIOD) % 4
        # phase 0,2 → 0.0 (open);  1 → 1.0 (full close);  3 → 0.5 (half close)
        fraction = {0: 0.0, 1: 1.0, 2: 0.0, 3: 0.5}[phase]
        for bp in fabric.cspace_parts:
            name = bp['name']
            target = gripper_lo[name] + fraction * (gripper_hi[name] - gripper_lo[name])
            targets[name + "_cspace"][:] = target

    elif target_generate:
        if current_mode == "cspace_pos":
            target_cycle = (steps_in_mode // int(2 * control_rate)) % 2
            if target_cycle == 0:
                # Random arm AND random gripper target.
                for bp in fabric.arm_parts + fabric.cspace_parts:
                    indices = bp['joint_indices']
                    lo = all_lower[indices]
                    hi = all_upper[indices]
                    targets[bp['name'] + "_cspace"].copy_(
                        lo + (hi - lo) * torch.rand(
                            batch_size, len(indices), device=device))
            else:
                # Back to default config — for the gripper that's 0 (open end).
                for bp in fabric.arm_parts + fabric.cspace_parts:
                    targets[bp['name'] + "_cspace"].copy_(
                        fabric.default_config[:, bp['joint_indices']])
            targets["torque"].zero_()

        elif current_mode == "arm_pose_other_cspace_pos":
            for bp in fabric.arm_parts:
                name = bp['name']
                palm_target = init_palm_poses[name].clone()
                palm_target[:, 0] = x_sign * torch.rand(batch_size, device=device)
                palm_target[:, 1] = 1.5 * torch.rand(batch_size, device=device) - 0.75
                palm_target[:, 2] = torch.rand(batch_size, device=device)
                palm_target[:, 3:] = init_palm_poses[name][:, 3:] + \
                    np.pi / 2 * (2 * torch.rand(batch_size, 3, device=device) - 1)
                targets[name + "_pose"].copy_(palm_target)
            # Random gripper target each 2-s tick.
            for bp in fabric.cspace_parts:
                indices = bp['joint_indices']
                lo = all_lower[indices]
                hi = all_upper[indices]
                targets[bp['name'] + "_cspace"].copy_(
                    lo + (hi - lo) * torch.rand(
                        batch_size, len(indices), device=device))
            targets["torque"].zero_()

        elif current_mode == "arm_pose_other_torque":
            for bp in fabric.arm_parts:
                name = bp['name']
                palm_target = init_palm_poses[name].clone()
                palm_target[:, 0] = x_sign * torch.rand(batch_size, device=device)
                palm_target[:, 1] = 1.5 * torch.rand(batch_size, device=device) - 0.75
                palm_target[:, 2] = torch.rand(batch_size, device=device)
                palm_target[:, 3:] = init_palm_poses[name][:, 3:] + \
                    np.pi / 2 * (2 * torch.rand(batch_size, 3, device=device) - 1)
                targets[name + "_pose"].copy_(palm_target)
            targets["torque"].zero_()

        elif current_mode == "torque":
            torque = torch.zeros(batch_size, num_joints, device=device)
            for bp in fabric.body_parts:
                indices = bp['joint_indices']
                peak = bp['peak_torque']
                signs = 2 * torch.randint(0, 2, (batch_size, len(indices)), device=device) - 1
                torque[:, indices] = peak * signs.float()
            targets["torque"].copy_(torque)

    q_prev = q.detach()
    qd_prev = qd.detach()

    # --- Animate dynamic walls ---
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
        for k in range(2):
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

        # Pose targets + get_palm_pose readings live in the arm's declared
        # `pose_target_frame`. For droid this is `panda_link0` (the URDF
        # root), so the conversion is a numerical no-op, but composing
        # through transform_pose_target_to_world_transform keeps the example
        # uniform with the mobile-base examples.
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

        if args.dynamic_walls and _wall_initial_poses and hasattr(robot_visualizer, 'object_handles'):
            obj_names = world_model.get_object_names()
            for bi in range(batch_size):
                for ji, oname in enumerate(obj_names):
                    if oname in _wall_initial_poses and ji < len(robot_visualizer.object_handles[bi]):
                        slots = world_model._object_slot_map[oname]
                        for ei, si in slots:
                            if ei == bi:
                                tf7 = world_model.mesh_transforms[bi, si]
                                pos = tf7[:3] + robot_visualizer.robot_base_positions[bi]
                                robot_visualizer.object_handles[bi][ji].set_world_pose(
                                    position=pos, orientation=tf7[3:7])
                                break

        sphere_dists = fabric.base_fabric_repulsion.signed_distance if render_spheres else None

        # Expand q from the fabric's INDEPENDENT cspace (size num_joints) up
        # to the FULL cspace (size num_joints_full) that the visualizer's
        # articulation expects — for the Robotiq this fills in the 5 mimic
        # joints so the gripper visibly closes. No-op for non-mimic robots.
        q_full = fabric.expand_q(q_prev)
        qd_full = fabric.expand_q(torch.zeros_like(qd_prev))
        robot_visualizer.render(
            q_full,
            qd_full,
            sphere_position,
            target_pose=viz_target_pose,
            current_pose=viz_current_pose,
            signed_distances=sphere_dists)

    # --- Print status ---
    # The JL taskmaps return normalized (limit - q)/range; scale back to real
    # joint-space units for reporting.
    joint_range = all_upper - all_lower
    dist_to_upper_limit = fabric.get_taskmap_position("upper_joint_limit") * joint_range
    dist_to_lower_limit = fabric.get_taskmap_position("lower_joint_limit") * joint_range
    collision = fabric.collision_status.max().item()
    cur_joint_lim = min(dist_to_upper_limit.min().item(), dist_to_lower_limit.min().item())
    min_joint_lim_ever = min(min_joint_lim_ever, cur_joint_lim)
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

    # Real-time pacing
    expected_time = (i + 1) * timestep
    elapsed = time.time() - start
    if elapsed < expected_time:
        time.sleep(expected_time - elapsed)
    fps_meter.tick()

fps_meter.report()

if use_viz:
    print('Destroying visualizer')
    robot_visualizer.close()

print('Done')
