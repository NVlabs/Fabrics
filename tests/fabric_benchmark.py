#!/usr/bin/env python3
"""
Headless benchmark: measures joint velocity and violations across robots and modes.
Runs 10s per mode, reports mean joint speed, min joint limit distance, min collision distance.

Usage:
  conda run -n isaaclab_main_dextrah python tests/speed_tuning_benchmark.py --robot kuka_allegro --batch_size 100
  conda run -n isaaclab_main_dextrah python tests/speed_tuning_benchmark.py --robot rizon4s_sharpa --batch_size 100

Override params via --override key=value (e.g. --override forcing_metric_scalar=0.001)
"""
import argparse
import time
import json
import sys

import torch
import numpy as np

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.integrator.integrators import DisplacementIntegrator
from fabrics_sim.utils.utils import initialize_warp, capture_fabric
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel

torch.set_printoptions(precision=4)
parser = argparse.ArgumentParser()
parser.add_argument('--robot', type=str, required=True)
parser.add_argument('--batch_size', type=int, default=100)
parser.add_argument('--mode_seconds', type=float, default=10.)
parser.add_argument('--override', nargs='*', default=[],
                    help='key=value overrides for body_repulsion or joint_limit_repulsion params')
parser.add_argument('--no_world', action='store_true', help='Force empty world')
parser.add_argument('--no_barriers', action='store_true', help='Run with zero barrier strength (speed ceiling)')
parser.add_argument('--dynamic_walls', action='store_true', help='Animate walls with sine waves')
parser.add_argument('--json', action='store_true', help='Output JSON instead of table')
parser.add_argument('--seed', type=int, default=None, help='Random seed for deterministic runs')
parser.add_argument('--no_graph', action='store_true', help='Disable CUDA graph capture')
args = parser.parse_args()

if args.seed is not None:
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

device_int = 0
device = f'cuda:{device_int}'
initialize_warp(str(device_int))

batch_size = args.batch_size
control_rate = 60.
timestep = 1. / control_rate

# World
if args.no_world:
    world_filename = None
else:
    world_filename = args.robot + '_boxes'

try:
    world_model = WorldMeshesModel(batch_size=batch_size,
                                   max_objects_per_env=20,
                                   device=device,
                                   world_filename=world_filename)
except Exception:
    world_model = WorldMeshesModel(batch_size=batch_size,
                                   max_objects_per_env=20,
                                   device=device,
                                   world_filename=None)
    print(f'[WARN] World {world_filename} not found, using empty world', file=sys.stderr)

object_ids, object_indicator, object_transforms, object_velocities = world_model.get_object_ids()

# Dynamic walls setup
import math as _math
# (axis, amplitude, period)
_amp_scale = 1.0
_wall_animations = {
    'left_wall':  (1, 0.15 * _amp_scale, 5.0),
    'right_wall': (1, -0.15 * _amp_scale, 5.0),
    'back_wall':  (0, -0.12 * _amp_scale, 6.0),
    'front_wall': (0, 0.12 * _amp_scale, 6.0),
    'top_wall':   (2, -0.10 * _amp_scale, 7.0),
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

# Fabric
fabric = GlobalFabric(args.robot + '.yaml', batch_size, device, timestep,
                       graph_capturable=not args.no_graph)

# Apply overrides — must patch the actual fabric term params, not the YAML dict,
# because GlobalFabric passes a shallow copy (dict()) to the term constructors.
body_repulsion_keys = set(fabric.fabric_params['body_repulsion'].keys())
jl_keys = set(fabric.fabric_params['joint_limit_repulsion'].keys())

for ov in args.override:
    key, val = ov.split('=', 1)
    val = float(val)
    # Support explicit section prefixes: "jl.key" or "body.key" to disambiguate
    # shared keys like damping_gain and metric_scalar.
    force_jl = key.startswith('jl.')
    force_body = key.startswith('body.')
    bare_key = key.split('.', 1)[1] if (force_jl or force_body) else key
    target_body = force_body or (not force_jl and bare_key in body_repulsion_keys)
    target_jl = force_jl or (not force_body and bare_key in jl_keys)
    if target_body and bare_key in body_repulsion_keys:
        for term_name in ['repulsion', 'geom_repulsion']:
            term = fabric.get_fabric_term('identity', term_name)
            if term is not None:
                term.params[bare_key] = val
        print(f'[OVERRIDE] body_repulsion.{bare_key} = {val}', file=sys.stderr)
    if target_jl and bare_key in jl_keys:
        for jl_tm in ['upper_joint_limit', 'lower_joint_limit']:
            term = fabric.get_fabric_term(jl_tm, 'joint_limit_repulsion')
            if term is not None:
                term.params[bare_key] = val
                if bare_key in ('metric_scalar', 'max_metric', 'metric_exploder_offset'):
                    term.params['metric_scalar'] = torch.tensor(term.params['metric_scalar'], device=device) if not isinstance(term.params['metric_scalar'], torch.Tensor) else term.params['metric_scalar']
                    term.params['max_metric'] = torch.tensor(term.params['max_metric'], device=device) if not isinstance(term.params['max_metric'], torch.Tensor) else term.params['max_metric']
                    term._min_x_delta = term.compute_min_x_delta()
        print(f'[OVERRIDE] joint_limit_repulsion.{bare_key} = {val}', file=sys.stderr)

num_joints = fabric.num_joints
integrator = DisplacementIntegrator(fabric)

# Initial state
q = fabric.default_config.clone().contiguous()
qd = torch.zeros(batch_size, num_joints, device=device)
qdd = torch.zeros(batch_size, num_joints, device=device)

# PCA for kuka_allegro hands
pca_eigenvectors = None
pca_mins = None
pca_maxs = None
pca_offset = None
if args.robot == "kuka_allegro":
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
    pca_offset = torch.zeros(16, device=device)
    pca_offset[12] = 1.57

def sample_hand_targets_from_pca(bs):
    coeffs = pca_mins + (pca_maxs - pca_mins) * torch.rand(bs, 5, device=device)
    return pca_offset + coeffs @ pca_eigenvectors

# Pre-allocate targets
targets = {}
all_lower = fabric.lower_joint_limits()
all_upper = fabric.upper_joint_limits()

for bp in fabric.arm_parts:
    name = bp['name']
    targets[name + "_cspace"] = fabric.default_config[:, bp['joint_indices']].clone()
    targets[name + "_pose"] = torch.zeros(batch_size, 6, device=device)

for bp in fabric.cspace_parts:
    name = bp['name']
    if pca_eigenvectors is not None and bp['type'] == 'hand':
        targets[name + "_cspace"] = sample_hand_targets_from_pca(batch_size)
    else:
        targets[name + "_cspace"] = fabric.default_config[:, bp['joint_indices']].clone()

targets["torque"] = torch.zeros(batch_size, num_joints, device=device)

# Sphere weights
sphere_weights = fabric.create_sphere_repulsion_weights()
hand_sphere_indices = []
for bp_name in fabric.get_body_part_names():
    bp = fabric.get_body_part(bp_name)
    if bp['type'] == 'hand':
        hand_sphere_indices.extend(fabric.get_sphere_indices_for_body_part(bp_name))

# Palm poses
init_palm_poses = {}
with torch.no_grad():
    for bp in fabric.arm_parts:
        name = bp['name']
        pose = fabric.get_palm_pose(q.detach(), "euler_zyx", arm_name=name)
        init_palm_poses[name] = pose.clone()
        targets[name + "_pose"].copy_(pose)

first_arm = fabric.arm_parts[0]['name'] if fabric.arm_parts else None
x_sign = 1.0
if first_arm and init_palm_poses[first_arm][0, 0].item() < 0:
    x_sign = -1.0

# Modes
modes = ["cspace_pos", "arm_pose_other_cspace_pos", "arm_pose_other_torque", "torque"]
steps_per_mode = int(control_rate * args.mode_seconds)

def generate_targets(mode):
    if mode == "cspace_pos":
        for bp in fabric.arm_parts:
            indices = bp['joint_indices']
            lo, hi = all_lower[indices], all_upper[indices]
            targets[bp['name'] + "_cspace"].copy_(lo + (hi - lo) * torch.rand(batch_size, len(indices), device=device))
        for bp in fabric.cspace_parts:
            indices = bp['joint_indices']
            lo, hi = all_lower[indices], all_upper[indices]
            targets[bp['name'] + "_cspace"].copy_(lo + (hi - lo) * torch.rand(batch_size, len(indices), device=device))
        targets["torque"].zero_()
    elif mode == "arm_pose_other_cspace_pos":
        for bp in fabric.arm_parts:
            name = bp['name']
            pt = init_palm_poses[name].clone()
            pt[:, 0] = x_sign * torch.rand(batch_size, device=device)
            pt[:, 1] = 1.5 * torch.rand(batch_size, device=device) - 0.75
            pt[:, 2] = torch.rand(batch_size, device=device)
            pt[:, 3:] = init_palm_poses[name][:, 3:] + np.pi/2 * (2*torch.rand(batch_size, 3, device=device) - 1)
            targets[name + "_pose"].copy_(pt)
        for bp in fabric.cspace_parts:
            indices = bp['joint_indices']
            lo, hi = all_lower[indices], all_upper[indices]
            targets[bp['name'] + "_cspace"].copy_(lo + (hi - lo) * torch.rand(batch_size, len(indices), device=device))
        targets["torque"].zero_()
    elif mode == "arm_pose_other_torque":
        for bp in fabric.arm_parts:
            name = bp['name']
            pt = init_palm_poses[name].clone()
            pt[:, 0] = x_sign * torch.rand(batch_size, device=device)
            pt[:, 1] = 1.5 * torch.rand(batch_size, device=device) - 0.75
            pt[:, 2] = torch.rand(batch_size, device=device)
            pt[:, 3:] = init_palm_poses[name][:, 3:] + np.pi/2 * (2*torch.rand(batch_size, 3, device=device) - 1)
            targets[name + "_pose"].copy_(pt)
        torque = torch.zeros(batch_size, num_joints, device=device)
        for bp in fabric.cspace_parts:
            indices = bp['joint_indices']
            peak = bp['peak_torque']
            signs = 2*torch.randint(0, 2, (batch_size, len(indices)), device=device) - 1
            torque[:, indices] = peak * signs.float()
        targets["torque"].copy_(torque)
    elif mode == "torque":
        torque = torch.zeros(batch_size, num_joints, device=device)
        for bp in fabric.body_parts:
            indices = bp['joint_indices']
            peak = bp['peak_torque']
            signs = 2*torch.randint(0, 2, (batch_size, len(indices)), device=device) - 1
            torque[:, indices] = peak * signs.float()
        targets["torque"].copy_(torque)


# Capture CUDA graph
common_inputs = {
    'batched_cspace_position': q.detach(),
    'batched_cspace_velocity': qd.detach(),
    'object_ids': object_ids,
    'object_indicator': object_indicator,
    'object_transforms': object_transforms,
    'object_velocities': object_velocities,
    'sphere_repulsion_weights': sphere_weights,
}
graph_inputs = {
    'targets': targets,
    'common_inputs': common_inputs,
}
use_graph = not args.no_graph
g = None
q_new = qd_new = qdd_new = None
if use_graph:
    fabric.set_action_mode("cspace_pos")
    g, q_new, qd_new, qdd_new = capture_fabric(
        fabric, q, qd, qdd, timestep, integrator, graph_inputs, device)

# Pre-allocate GPU accumulators for measurement (avoid per-step .item() syncs)
num_spheres = len(fabric.collision_sphere_radii)
_speed_buf = torch.zeros(steps_per_mode, device=device)
_jl_min_buf = torch.zeros(steps_per_mode, batch_size, device=device)
_col_min_buf = torch.zeros(steps_per_mode, batch_size, device=device)

# SPARC (Spectral Arc Length) smoothness metric — store qd history for env 0
# Balasubramanian et al. 2015, J NeuroEngineering and Rehabilitation
_qd_history = torch.zeros(steps_per_mode, num_joints, device=device)

def sparc(speed_profile, fs, fc=10.0, padlevel=4, amp_th=0.05):
    """Spectral arc length smoothness metric. Returns negative value; closer to 0 = smoother."""
    nfft = int(2 ** (np.ceil(np.log2(len(speed_profile))) + padlevel))
    freq = np.arange(0, fs, fs / nfft)
    Mf = np.abs(np.fft.fft(speed_profile, nfft))
    Mf_max = Mf.max()
    if Mf_max < 1e-10:
        return 0.0  # zero movement
    Mf = Mf / Mf_max
    # Select spectrum within cutoff frequency
    fc_mask = freq <= fc
    f_sel = freq[fc_mask]
    Mf_sel = Mf[fc_mask]
    # Amplitude threshold cutoff
    above_th = np.where(Mf_sel >= amp_th)[0]
    if len(above_th) < 2:
        return 0.0
    f_sel = f_sel[above_th[0]:above_th[-1] + 1]
    Mf_sel = Mf_sel[above_th[0]:above_th[-1] + 1]
    if len(f_sel) < 2:
        return 0.0
    # Arc length of normalized spectrum
    f_range = f_sel[-1] - f_sel[0]
    if f_range < 1e-10:
        return 0.0
    df = np.diff(f_sel) / f_range
    dMf = np.diff(Mf_sel)
    return -np.sum(np.sqrt(df ** 2 + dMf ** 2))

# Run benchmark
results = {}
for mode in modes:
    # Reset state
    q.copy_(fabric.default_config)
    qd.zero_()
    qdd.zero_()
    sphere_weights[:, :] = 1.0  # all spheres active

    for step in range(steps_per_mode):
        if step % int(2 * control_rate) == 0:
            generate_targets(mode)

        # Animate dynamic walls
        if args.dynamic_walls and _wall_initial_poses:
            sim_time = step * timestep
            for wname, (axis, amp, period) in _wall_animations.items():
                if wname not in _wall_initial_poses:
                    continue
                init = _wall_initial_poses[wname]
                pos = list(init['pos'])
                pos[axis] += amp * _math.sin(2.0 * _math.pi * sim_time / period)
                world_model.set_transform(wname, 'all',
                                          position=pos, quaternion=init['quat'])
            world_model.update_velocities()

        fabric.set_action_mode(mode)
        if use_graph:
            g.replay()
            q.copy_(q_new)
            qd.copy_(qd_new)
            qdd.copy_(qdd_new)
        else:
            # Update common_inputs with current state (q/qd may have been reassigned)
            common_inputs['batched_cspace_position'] = q.detach()
            common_inputs['batched_cspace_velocity'] = qd.detach()
            fabric.set_features(
                targets, **common_inputs)
            q, qd, qdd = integrator.step(q.detach(), qd.detach(), qdd.detach(), timestep)

        # Accumulate on GPU — no .item() sync
        _speed_buf[step] = qd.abs().mean()
        _qd_history[step] = qd[0]  # env 0 for SPARC

        dist_upper = fabric.get_taskmap_position("upper_joint_limit")
        dist_lower = fabric.get_taskmap_position("lower_joint_limit")
        _jl_min_buf[step] = torch.min(dist_upper.min(dim=1).values, dist_lower.min(dim=1).values)

        signed_dists = fabric.base_fabric_repulsion.signed_distance
        _col_min_buf[step] = signed_dists.min(dim=1).values

    # Single GPU sync at end of mode
    torch.cuda.synchronize()
    avg_speed = _speed_buf.mean().item()
    min_jl = _jl_min_buf.min().item()
    min_col = _col_min_buf.min().item()
    jl_violation_envs = (_jl_min_buf < 0).sum().item()
    col_violation_envs = (_col_min_buf < 0).sum().item()
    total_eval_points = steps_per_mode * batch_size

    # Compute SPARC per joint, average across joints
    qd_np = _qd_history.cpu().numpy()
    sparc_vals = []
    for j in range(num_joints):
        speed_j = np.abs(qd_np[:, j])
        sal = sparc(speed_j, control_rate)
        sparc_vals.append(sal)
    avg_sparc = float(np.mean(sparc_vals))

    results[mode] = {
        'avg_speed': round(avg_speed, 4),
        'min_jl_dist': round(min_jl, 4),
        'min_col_dist': round(min_col, 4),
        'jl_violation_envs': jl_violation_envs,
        'col_violation_envs': col_violation_envs,
        'total_eval_points': total_eval_points,
        'sparc': round(avg_sparc, 4),
    }

# Output
if args.json:
    output = {'robot': args.robot, 'batch_size': batch_size, 'results': results}
    print(json.dumps(output))
else:
    total_pts = results[modes[0]]['total_eval_points']
    print(f"\n{'='*100}")
    print(f"Robot: {args.robot}  |  Batch: {batch_size}  |  Seconds/mode: {args.mode_seconds}  |  Eval pts/mode: {total_pts}")
    print(f"{'='*100}")
    print(f"{'Mode':<30} {'AvgSpeed':>10} {'MinJL':>10} {'MinCol':>10} {'JL_Viol':>12} {'JL%':>8} {'Col_Viol':>12} {'Col%':>8} {'SPARC':>8}")
    print(f"{'-'*110}")
    for mode in modes:
        r = results[mode]
        tp = r['total_eval_points']
        jl_pct = 100.0 * r['jl_violation_envs'] / tp if tp > 0 else 0
        col_pct = 100.0 * r['col_violation_envs'] / tp if tp > 0 else 0
        print(f"{mode:<30} {r['avg_speed']:>10.4f} {r['min_jl_dist']:>10.4f} {r['min_col_dist']:>10.4f} "
              f"{r['jl_violation_envs']:>12} {jl_pct:>7.2f}% {r['col_violation_envs']:>12} {col_pct:>7.2f}% {r['sparc']:>8.2f}")
    print(f"{'='*110}\n")
