#!/usr/bin/env python3
"""
Sweep tuning configs across robots. Each config runs in a SEPARATE subprocess
to avoid Python module caching issues.

Usage:
  conda run -n isaaclab_main_dextrah python tests/tune_sweep.py
"""
import subprocess
import json
import sys
import math

ROBOTS = [
    ('kuka_allegro', False),      # with world
    ('rizon4s_sharpa', False),    # with world
]

# Enable dynamic walls for all runs
DYNAMIC_WALLS = True

# Quick sanity-check configs. For serious optimization use cmaes_tune.py.
CONFIGS = {
    'baseline': [],
    'accel_low':  ['constant_accel=10.', 'constant_accel_geom=100.'],
    'accel_high': ['constant_accel=30.', 'constant_accel_geom=200.'],
}

def run_benchmark(robot, no_world, config_name, overrides, batch_size=100, mode_seconds=10):
    cmd = [
        sys.executable, 'tests/fabric_benchmark.py',
        '--robot', robot,
        '--batch_size', str(batch_size),
        '--mode_seconds', str(mode_seconds),
        '--json',
    ]
    if no_world:
        cmd.append('--no_world')
    if DYNAMIC_WALLS and not no_world:
        cmd.append('--dynamic_walls')
    if overrides:
        cmd.append('--override')
        cmd.extend(overrides)

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

    # Parse JSON from stdout (last line)
    for line in result.stdout.strip().split('\n'):
        line = line.strip()
        if line.startswith('{'):
            return json.loads(line)

    print(f'[ERROR] {robot}/{config_name}: {result.stderr[-500:]}', file=sys.stderr)
    return None

# Run all combos
all_results = {}
total = len(CONFIGS) * len(ROBOTS)
done = 0

for config_name, overrides in CONFIGS.items():
    all_results[config_name] = {}
    for robot, no_world in ROBOTS:
        done += 1
        print(f'[{done}/{total}] {config_name} / {robot}...', file=sys.stderr)
        data = run_benchmark(robot, no_world, config_name, overrides)
        if data:
            all_results[config_name][robot] = data['results']
        else:
            all_results[config_name][robot] = None

# Print summary table
print(f"\n{'='*120}")
print(f"{'Config':<20} {'Robot':<18} {'cspace_spd':>10} {'pose_spd':>10} {'ptorq_spd':>10} {'torq_spd':>10} {'avg_spd':>10} {'MinJL':>8} {'MinCol':>8} {'JL_V':>6} {'Col_V':>6}")
print(f"{'='*120}")

modes = ["cspace_pos", "arm_pose_other_cspace_pos", "arm_pose_other_torque", "torque"]

for config_name in CONFIGS:
    for robot, _ in ROBOTS:
        r = all_results[config_name].get(robot)
        if r is None:
            print(f"{config_name:<20} {robot:<18} {'ERROR':>10}")
            continue
        speeds = [r[m]['avg_speed'] for m in modes]
        avg_speed = sum(speeds) / len(speeds)
        min_jl = min(r[m]['min_jl_dist'] for m in modes)
        min_col = min(r[m]['min_col_dist'] for m in modes)
        jl_v = sum(r[m]['jl_violation_envs'] for m in modes)
        col_v = sum(r[m]['col_violation_envs'] for m in modes)
        print(f"{config_name:<20} {robot:<18} {speeds[0]:>10.4f} {speeds[1]:>10.4f} {speeds[2]:>10.4f} {speeds[3]:>10.4f} {avg_speed:>10.4f} {min_jl:>8.4f} {min_col:>8.4f} {jl_v:>6} {col_v:>6}")
    print(f"{'-'*120}")

print(f"{'='*120}")
