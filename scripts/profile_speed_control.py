# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Profile the speed trajectory a GlobalFabric produces on a single maneuver.

Drives the fabric to one fixed target and records, every control step, the
quantity the speed-control machinery actually caps: the driving taskmap's speed
measured the way its own cap measures it, expressed as a fraction of that cap.
The intent is to see the *shape* of the speed profile between rest and the goal
-- how abruptly it starts, whether it holds a clean cruise, and how it stops.

Two maneuvers, exercising the two speed-control modes:
    pose   -- palm pose target, capped in grouped_l2 (Cartesian speed per
              control point)
    cspace -- arm joint target, capped in per_coordinate (per-joint speed)

Example:
    python scripts/profile_speed_control.py --maneuver cspace --speed_scale 0.3
"""

# Standard Library
import argparse
import csv

# Third party
import torch

# Fabrics imports
from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.integrator.integrators import DisplacementIntegrator
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel


def parse_args():
    parser = argparse.ArgumentParser(description='Speed-control profile.')
    parser.add_argument('--robot', type=str, default='kuka_allegro',
                        help='Robot config name.')
    parser.add_argument('--maneuver', type=str, default='pose',
                        choices=('pose', 'cspace'),
                        help='Which attractor drives, and so which cap is under test.')
    parser.add_argument('--speed_scale', type=float, required=True,
                        help='Absolute velocity-cap derating applied to every '
                             'speed-controlled taskmap.')
    parser.add_argument('--control_rate', type=float, default=60.,
                        help='Control/integration rate in Hz.')
    parser.add_argument('--duration', type=float, default=6.0,
                        help='Simulated seconds to run the maneuver for.')
    parser.add_argument('--empty_world', action='store_true',
                        help='Run without the robot _boxes world.')
    parser.add_argument('--csv', type=str, default=None,
                        help='Optional path to write the full per-step trace to.')
    return parser.parse_args()


def driving_taskmap(fabric, maneuver, arm_name):
    """The taskmap whose cap the maneuver is testing."""
    if maneuver == 'pose':
        return arm_name + '_palm'
    if maneuver == 'cspace':
        return arm_name + '_cspace'
    raise ValueError(f"unknown maneuver {maneuver!r}")


def speed_over_cap(fabric, taskmap_name, term, q, qd):
    """Taskmap speed as a fraction of its own cap, measured as the cap measures it.

    Returns the largest ratio over coordinates (per_coordinate) or over groups
    (grouped_l2), which is the quantity the cap actually bounds. None until the
    cap buffers exist, which is after the first force eval.
    """
    cap = term.effective_velocity_max
    if cap is None:
        return None
    _, jac = fabric.get_taskmap(taskmap_name)(q, None)
    xd = torch.bmm(jac, qd.unsqueeze(2)).squeeze(2)
    if term.speed_control_mode == 'per_coordinate':
        return (xd.abs() / cap).max().item()
    if term.speed_control_mode == 'grouped_l2':
        grouped = xd.reshape(xd.shape[0], cap.shape[1], -1)
        speed = torch.linalg.norm(grouped, dim=2, keepdim=True)
        return (speed / cap).max().item()
    raise ValueError(f"unknown speed_control_mode {term.speed_control_mode!r}")


def build_targets(fabric, q, maneuver, arm_name, arm_indices, device):
    """Targets holding everything at its default except the maneuver's own.

    Both targets are displacements from the starting configuration, so the same
    maneuver is comparable across robots; the cspace offset is clipped into the
    joint limits so it stays feasible.
    Returns (targets, goal) where goal is what the trace measures distance to.
    """
    batch_size = q.shape[0]
    targets = {}
    for body_part in fabric.body_parts:
        targets[body_part['name'] + '_cspace'] = \
            fabric.default_config[:, body_part['joint_indices']].clone()
    for arm_part in fabric.arm_parts:
        with torch.no_grad():
            targets[arm_part['name'] + '_pose'] = fabric.get_palm_pose(
                q, 'euler_zyx', arm_name=arm_part['name']).clone()
    targets['torque'] = torch.zeros(batch_size, fabric.num_joints, device=device)

    if maneuver == 'pose':
        # Displacement from wherever this robot starts, rather than a fixed
        # point, so the same maneuver is comparable across robots with different
        # workspaces and palm-frame conventions.
        pose_target = targets[arm_name + '_pose'].clone()
        reach_sign = 1. if pose_target[0, 0].item() > 0 else -1.
        pose_target[:, 0] += reach_sign * 0.10
        pose_target[:, 1] += 0.10
        pose_target[:, 2] -= 0.18
        targets[arm_name + '_pose'].copy_(pose_target)
        return targets, pose_target[:, :3].clone()

    lower = fabric.lower_joint_limits()[arm_indices]
    upper = fabric.upper_joint_limits()[arm_indices]
    offset = torch.full((len(arm_indices),), 0.8, device=device)
    offset[1::2] *= -1.
    cspace_target = torch.clamp(
        fabric.default_config[:, arm_indices] + offset, lower, upper)
    targets[arm_name + '_cspace'].copy_(cspace_target)
    return targets, cspace_target.clone()


def main():
    args = parse_args()
    batch_size = 1
    device_int = 0
    device = 'cuda:' + str(device_int)
    initialize_warp(str(device_int))

    timestep = 1. / args.control_rate

    world_model = WorldMeshesModel(
        batch_size=batch_size, max_objects_per_env=20, device=device,
        world_filename=None if args.empty_world else args.robot + '_boxes')
    object_ids, object_indicator, object_transforms, object_velocities = \
        world_model.get_object_ids()

    fabric = GlobalFabric(args.robot + '.yaml', batch_size, device, timestep,
                          graph_capturable=False)
    integrator = DisplacementIntegrator(fabric)

    fabric.set_speed_scale(args.speed_scale, fabric.speed_controlled_taskmaps())

    arm_name = fabric.arm_parts[0]['name']
    arm_indices = fabric.arm_parts[0]['joint_indices']
    taskmap_name = driving_taskmap(fabric, args.maneuver, arm_name)
    term = fabric.get_fabric_term(taskmap_name, 'attractor')

    q = fabric.default_config.clone().contiguous()
    qd = torch.zeros(batch_size, fabric.num_joints, device=device)
    qdd = torch.zeros(batch_size, fabric.num_joints, device=device)

    targets, goal = build_targets(fabric, q.detach(), args.maneuver, arm_name,
                                  arm_indices, device)
    sphere_weights = fabric.create_sphere_repulsion_weights()
    fabric.set_action_mode(
        'cspace_pos' if args.maneuver == 'cspace' else 'arm_pose_other_cspace_pos')

    print(f'{args.maneuver} maneuver on {taskmap_name} '
          f'({term.speed_control_mode}), speed_scale {args.speed_scale}')

    trace = []
    for i in range(int(args.control_rate * args.duration)):
        fabric.set_features(
            targets,
            batched_cspace_position=q.detach(),
            batched_cspace_velocity=qd.detach(),
            object_ids=object_ids,
            object_indicator=object_indicator,
            object_transforms=object_transforms,
            object_velocities=object_velocities,
            sphere_repulsion_weights=sphere_weights)

        with torch.no_grad():
            ratio = speed_over_cap(fabric, taskmap_name, term,
                                   q.detach(), qd.detach())
            if args.maneuver == 'pose':
                reached = fabric.get_palm_pose(
                    q.detach(), 'euler_zyx', arm_name=arm_name)[:, :3]
            else:
                reached = q.detach()[:, arm_indices]
            trace.append({
                'time': i * timestep,
                'distance': torch.linalg.norm(reached - goal).item(),
                'speed_over_cap': 0. if ratio is None else ratio,
            })

        q, qd, qdd = integrator.step(q.detach(), qd.detach(), qdd.detach(), timestep)

    print(f'\n{"t":>7} {"dist":>9} {"speed/cap":>10}')
    for row in trace:
        print(f'{row["time"]:7.3f} {row["distance"]:9.4f} '
              f'{row["speed_over_cap"]:10.3f}')

    if args.csv:
        with open(args.csv, 'w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(trace[0].keys()))
            writer.writeheader()
            writer.writerows(trace)
        print(f'\nwrote {args.csv}')


if __name__ == '__main__':
    main()
