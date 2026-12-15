#!/usr/bin/env python3
"""
Compare fabric rollout traces between URDF (warp.sim) and Newton loading paths.

Usage:
  # Step 1: Generate URDF trace (warp < 1.10 env)
  conda run -n isaaclab_main_dextrah python tests/test_newton_vs_urdf.py --robot kuka_allegro --output traces_urdf.pt

  # Step 2: Generate Newton trace (warp >= 1.10 + newton env)
  conda run -n fabric_newton python tests/test_newton_vs_urdf.py --robot kuka_allegro --output traces_newton.pt

  # Step 3: Compare
  python tests/test_newton_vs_urdf.py --compare traces_urdf.pt traces_newton.pt
"""
import argparse
import sys
import os

import torch
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--robot', type=str, default=None, help='Robot config name')
parser.add_argument('--batch_size', type=int, default=10)
parser.add_argument('--num_steps', type=int, default=600, help='Steps to roll out (600 = 10s at 60Hz)')
parser.add_argument('--output', type=str, default=None, help='Output trace file (.pt)')
parser.add_argument('--compare', nargs=2, default=None, help='Two trace files to compare')
parser.add_argument('--seed', type=int, default=42)
args = parser.parse_args()


def generate_trace(robot, batch_size, num_steps, seed, output_path):
    """Roll out a fabric and save the trace."""

    sys.path.insert(0, 'src')
    from fabrics_sim.utils.utils import initialize_warp
    from fabrics_sim.utils.warp_compat import HAS_NEWTON
    from fabrics_sim.fabrics.global_fabric import GlobalFabric
    from fabrics_sim.integrator.integrators import DisplacementIntegrator
    from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel

    initialize_warp('0')
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    device = 'cuda:0'
    timestep = 1. / 60.

    print(f"Backend: {'Newton' if HAS_NEWTON else 'URDF (warp.sim)'}")
    print(f"Robot: {robot}, batch_size: {batch_size}, num_steps: {num_steps}")

    # World
    world_filename = robot + '_boxes'
    try:
        world_model = WorldMeshesModel(batch_size=batch_size, max_objects_per_env=20,
                                       device=device, world_filename=world_filename)
    except Exception:
        world_model = WorldMeshesModel(batch_size=batch_size, max_objects_per_env=20,
                                       device=device, world_filename=None)
    object_ids, object_indicator, object_transforms, object_velocities = world_model.get_object_ids()

    # Fabric
    fabric = GlobalFabric(robot + '.yaml', batch_size, device, timestep, graph_capturable=False)
    integrator = DisplacementIntegrator(fabric)

    num_joints = fabric.num_joints
    num_spheres = len(fabric.collision_sphere_radii)

    print(f"num_joints: {num_joints}")
    print(f"num_spheres: {num_spheres}")
    print(f"joint_names: {fabric.joint_names}")

    # Initial state
    q = fabric.default_config.clone()
    qd = torch.zeros(batch_size, num_joints, device=device)
    qdd = torch.zeros(batch_size, num_joints, device=device)

    # Targets — cspace targets at random positions within joint limits
    targets = {}
    for bp in fabric.body_parts:
        name = bp['name']
        targets[name + "_cspace"] = q[:, bp['joint_indices']].clone()
    for ap in fabric.arm_parts:
        name = ap['name']
        targets[name + "_pose"] = torch.zeros(batch_size, 6, device=device)
    targets["torque"] = torch.zeros(batch_size, num_joints, device=device)

    sphere_weights = torch.ones(batch_size, num_spheres, device=device)
    fabric.set_action_mode("cspace_pos")

    # Generate random cspace targets
    torch.manual_seed(seed + 1)
    all_lower = fabric.lower_joint_limits()  # (num_joints,)
    all_upper = fabric.upper_joint_limits()  # (num_joints,)
    for bp in fabric.body_parts:
        indices = bp['joint_indices']
        lo = all_lower[indices].unsqueeze(0)  # (1, len(indices))
        hi = all_upper[indices].unsqueeze(0)
        targets[bp['name'] + "_cspace"].copy_(lo + (hi - lo) * torch.rand(batch_size, len(indices), device=device))

    # Storage
    q_trace = torch.zeros(num_steps, batch_size, num_joints)
    qd_trace = torch.zeros(num_steps, batch_size, num_joints)
    qdd_trace = torch.zeros(num_steps, batch_size, num_joints)
    dist_trace = torch.zeros(num_steps, batch_size, num_spheres)
    metric_trace = torch.zeros(num_steps, batch_size, num_joints, num_joints)
    force_trace = torch.zeros(num_steps, batch_size, num_joints)

    print(f"Rolling out {num_steps} steps...")
    for step in range(num_steps):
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

        # Save after integration — integrator stores metric/force internally
        q_trace[step] = q.detach().cpu()
        qd_trace[step] = qd.detach().cpu()
        qdd_trace[step] = qdd.detach().cpu()
        metric_trace[step] = integrator._masses.detach().cpu()
        force_trace[step] = integrator._forces.detach().cpu()

        signed_dists = fabric.base_fabric_repulsion.signed_distance
        if signed_dists is not None:
            dist_trace[step] = signed_dists.detach().cpu()

        if step % 100 == 0:
            print(f"  step {step}: q_mean={q.mean().item():.6f}  "
                  f"qd_mean={qd.abs().mean().item():.6f}  "
                  f"min_dist={dist_trace[step].min().item():.4f}")

    trace = {
        'robot': robot,
        'backend': 'newton' if HAS_NEWTON else 'urdf',
        'batch_size': batch_size,
        'num_steps': num_steps,
        'num_joints': num_joints,
        'num_spheres': num_spheres,
        'joint_names': fabric.joint_names,
        'default_config': fabric.default_config.cpu(),
        'sphere_radii': torch.tensor(fabric.collision_sphere_radii),
        'q': q_trace,
        'qd': qd_trace,
        'qdd': qdd_trace,
        'signed_distance': dist_trace,
        'metric': metric_trace,
        'force': force_trace,
        'seed': seed,
    }

    torch.save(trace, output_path)
    print(f"Saved trace to {output_path}")
    print(f"  q shape: {q_trace.shape}")
    print(f"  final q_mean: {q_trace[-1].mean().item():.6f}")
    print(f"  final qd_mean: {qd_trace[-1].abs().mean().item():.6f}")


def compare_traces(path_a, path_b):
    """Compare two trace files."""
    a = torch.load(path_a, weights_only=False)
    b = torch.load(path_b, weights_only=False)

    print(f"Trace A: {a['backend']} backend, robot={a['robot']}")
    print(f"Trace B: {b['backend']} backend, robot={b['robot']}")
    print(f"{'='*80}")

    # Check structural match
    assert a['robot'] == b['robot'], f"Robot mismatch: {a['robot']} vs {b['robot']}"
    assert a['num_joints'] == b['num_joints'], f"Joint count mismatch: {a['num_joints']} vs {b['num_joints']}"
    assert a['num_spheres'] == b['num_spheres'], f"Sphere count mismatch: {a['num_spheres']} vs {b['num_spheres']}"
    assert a['num_steps'] == b['num_steps'], f"Step count mismatch"

    # If joint orderings differ, build a reorder map to align B's joints to A's ordering.
    joint_reorder = None
    if a['joint_names'] != b['joint_names']:
        # Check that both have the same set of joints
        if set(a['joint_names']) == set(b['joint_names']):
            b_name_to_idx = {n: i for i, n in enumerate(b['joint_names'])}
            joint_reorder = torch.tensor([b_name_to_idx[n] for n in a['joint_names']])
            print(f"Joint ordering differs — reordering B's joints to match A")
        else:
            print("WARNING: Joint name SETS differ — cannot reorder!")
            for i, (na, nb) in enumerate(zip(a['joint_names'], b['joint_names'])):
                if na != nb:
                    print(f"  joint {i}: '{na}' vs '{nb}'")
    else:
        print("Joint names: MATCH")

    def reorder_joints(tensor, key):
        """Reorder B's joint dimension to match A's ordering."""
        if joint_reorder is None:
            return tensor
        if key in ('q', 'qd', 'qdd', 'force'):
            # shape: (steps, batch, num_joints)
            return tensor[:, :, joint_reorder]
        elif key == 'metric':
            # shape: (steps, batch, num_joints, num_joints)
            return tensor[:, :, joint_reorder][:, :, :, joint_reorder]
        return tensor  # signed_distance etc. are per-sphere, not per-joint

    # Reorder default config and compare
    b_config = b['default_config']
    if joint_reorder is not None:
        b_config = b_config[:, joint_reorder]
    cfg_diff = (a['default_config'] - b_config).abs()
    print(f"Default config max diff: {cfg_diff.max().item():.8e}")

    # Compare sphere radii
    rad_diff = (a['sphere_radii'] - b['sphere_radii']).abs()
    print(f"Sphere radii max diff: {rad_diff.max().item():.8e}")

    # Compare traces
    fields = [
        ('q (joint positions)', 'q'),
        ('qd (joint velocities)', 'qd'),
        ('qdd (joint accelerations)', 'qdd'),
        ('signed_distance', 'signed_distance'),
        ('metric', 'metric'),
        ('force', 'force'),
    ]

    print(f"\n{'Field':<30} {'Max Diff':>12} {'Mean Diff':>12} {'Rel Max':>12}")
    print("-" * 70)

    all_pass = True
    for name, key in fields:
        b_data = reorder_joints(b[key], key)
        diff = (a[key] - b_data).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        denom = torch.max(a[key].abs(), b_data.abs()).clamp(min=1e-8)
        rel_diff = (diff / denom).max().item()
        print(f"{name:<30} {max_diff:>12.6e} {mean_diff:>12.6e} {rel_diff:>12.6e}")

        if max_diff > 0.01:
            all_pass = False

    # Per-step divergence for q
    b_q = reorder_joints(b['q'], 'q')
    q_diff_per_step = (a['q'] - b_q).abs().max(dim=2).values.max(dim=1).values
    print(f"\nPer-step max q diff (first 10): {q_diff_per_step[:10].tolist()}")
    print(f"Per-step max q diff (last 10):  {q_diff_per_step[-10:].tolist()}")

    # Step where divergence exceeds threshold
    threshold = 1e-6
    diverge_step = (q_diff_per_step > threshold).nonzero()
    if len(diverge_step) > 0:
        first_diverge = diverge_step[0].item()
        print(f"\nFirst step where q diff > {threshold}: step {first_diverge}")
    else:
        print(f"\nq diff never exceeds {threshold}")

    print(f"\n{'='*80}")
    if all_pass:
        print("PASS: All fields match within tolerance (max diff < 0.01)")
    else:
        print("FAIL: Some fields diverge significantly")
    return all_pass


if args.compare:
    success = compare_traces(args.compare[0], args.compare[1])
    sys.exit(0 if success else 1)
elif args.robot and args.output:
    generate_trace(args.robot, args.batch_size, args.num_steps, args.seed, args.output)
else:
    parser.print_help()
    sys.exit(1)
