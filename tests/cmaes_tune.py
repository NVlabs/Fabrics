#!/usr/bin/env python3
"""
CMA-ES optimization of fabric collision/JL parameters to maximize robot speed
while keeping collision and JL violation rates below a target threshold.

Usage:
  conda run -n isaaclab_main_dextrah python tests/cmaes_tune.py --max_violation_pct 1.0
  conda run -n isaaclab_main_dextrah python tests/cmaes_tune.py --max_violation_pct 0.1
"""

import argparse
import json
import subprocess
import sys
import math
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, 'src')
from fabrics_sim.utils.cmaes import CmaES

parser = argparse.ArgumentParser()
parser.add_argument('--max_violation_pct', type=float, default=1.0,
                    help='Max allowed violation rate (collision OR JL) as a percentage')
parser.add_argument('--max_iter', type=int, default=80,
                    help='Max CMA-ES generations')
parser.add_argument('--pop_size', type=int, default=None,
                    help='CMA-ES population size (default: 2*(4+floor(3*ln(n))))')
parser.add_argument('--batch_size', type=int, default=500,
                    help='Batch size per benchmark run')
parser.add_argument('--mode_seconds', type=int, default=10,
                    help='Seconds per action mode')
parser.add_argument('--workers', type=int, default=4,
                    help='Max parallel benchmark processes')
parser.add_argument('--seed', type=int, default=0,
                    help='Random seed for benchmark determinism')
parser.add_argument('--sparc_weight', type=float, default=0.01,
                    help='Weight for SPARC smoothness penalty in fitness')
args = parser.parse_args()

ROBOTS = [
    'kuka_allegro',
    'rizon4s_sharpa',
]

# Parameters to optimize: (name, log_space, low, high, initial, override_keys)
# override_keys: list of override key names this param maps to.
# For shared_metric_scalar, one search param maps to both forcing_metric_scalar and geom_metric_scalar.
PARAMS = [
    # Joint limit repulsion (jl. prefix to disambiguate shared keys)
    ('jl_soft_relu_gain',   True,  0.1,    50.,    2.,     ['jl.soft_relu_gain']),
    ('jl_metric_scalar',    True,  0.001,  0.1,    0.01,   ['jl.metric_scalar']),
    ('jl_damping_gain',     True,  0.1,    10.,    1.,     ['jl.damping_gain']),
    # Body repulsion (body. prefix for damping_gain to disambiguate)
    ('rescaled_min_dist',   True,  0.0001, 0.05,   0.001,  ['rescaled_min_dist']),
    ('shared_metric_scalar', True, 0.001,  0.1,    0.01,   ['forcing_metric_scalar', 'geom_metric_scalar']),
    ('constant_accel',      True,  2.,     200.,   20.,    ['constant_accel']),
    ('constant_accel_geom', True,  5.,     2000.,  150.,   ['constant_accel_geom']),
    ('body_damping_gain',   True,  5.,     1000.,  100.,   ['body.damping_gain']),
]

N_PARAMS = len(PARAMS)

# Default pop size: 2 * (4 + floor(3 * ln(n)))
if args.pop_size is None:
    args.pop_size = 2 * (4 + int(math.floor(3 * math.log(N_PARAMS))))
    print(f"Auto pop_size: 2*(4+floor(3*ln({N_PARAMS}))) = {args.pop_size}", file=sys.stderr)

def to_search_space(values):
    """Map real param values to [0,1] search space."""
    x = np.zeros(N_PARAMS)
    for i, (name, log_space, lo, hi, _, _) in enumerate(PARAMS):
        v = np.clip(values[i], lo, hi)
        if log_space:
            x[i] = (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo))
        else:
            x[i] = (v - lo) / (hi - lo)
    return x

def from_search_space(x):
    """Map search space back to real param values."""
    values = np.zeros(N_PARAMS)
    for i, (name, log_space, lo, hi, _, _) in enumerate(PARAMS):
        t = np.clip(x[i], -0.5, 1.5)  # soft bounds
        if log_space:
            values[i] = np.exp(np.log(lo) + t * (np.log(hi) - np.log(lo)))
        else:
            values[i] = lo + t * (hi - lo)
        values[i] = np.clip(values[i], lo, hi)
    return values

def build_overrides(values):
    """Build --override args from parameter values.

    Joint limit keys overlap with body repulsion keys (e.g. both have damping_gain,
    metric_scalar). The benchmark override handler dispatches by checking membership
    in body_repulsion_keys vs jl_keys, so the same key name sets the right section.
    We emit each override_key once with the shared value.
    """
    overrides = []
    for i, (name, _, _, _, _, override_keys) in enumerate(PARAMS):
        for key in override_keys:
            overrides.append(f'{key}={values[i]:.6g}')
    return overrides

def run_single_benchmark(robot, overrides, batch_size, mode_seconds, seed):
    """Run fabric_benchmark.py for one robot, return parsed JSON or None."""
    cmd = [
        sys.executable, 'tests/fabric_benchmark.py',
        '--robot', robot,
        '--batch_size', str(batch_size),
        '--mode_seconds', str(mode_seconds),
        '--dynamic_walls',
        '--json',
        '--seed', str(seed),
    ]
    if overrides:
        cmd.append('--override')
        cmd.extend(overrides)

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        for line in result.stdout.strip().split('\n'):
            line = line.strip()
            if line.startswith('{'):
                return json.loads(line)
    except (subprocess.TimeoutExpired, json.JSONDecodeError, Exception) as e:
        print(f'  [ERROR] {robot}: {e}', file=sys.stderr)
    return None

def evaluate_candidate(candidate_idx, values):
    """Evaluate one candidate across all robots. Returns (idx, fitness, info_dict)."""
    overrides = build_overrides(values)
    modes = ["cspace_pos", "arm_pose_other_cspace_pos", "arm_pose_other_torque", "torque"]

    total_speed = 0.0
    total_sparc = 0.0
    max_col_pct = 0.0
    max_jl_pct = 0.0
    n_robots = 0
    robot_info = {}

    for robot in ROBOTS:
        data = run_single_benchmark(robot, overrides, args.batch_size, args.mode_seconds, args.seed)
        if data is None:
            return candidate_idx, 1e6, {'error': True}

        r = data['results']
        speeds = [r[m]['avg_speed'] for m in modes]
        avg_speed = sum(speeds) / len(speeds)
        sparcs = [r[m].get('sparc', 0.0) for m in modes]
        avg_sparc = sum(sparcs) / len(sparcs)

        # Per-mode violation rates
        est_pts_per_mode = args.batch_size * args.mode_seconds * 60
        for m in modes:
            col_pct = 100.0 * r[m]['col_violation_envs'] / est_pts_per_mode
            jl_pct = 100.0 * r[m]['jl_violation_envs'] / est_pts_per_mode
            max_col_pct = max(max_col_pct, col_pct)
            max_jl_pct = max(max_jl_pct, jl_pct)

        total_speed += avg_speed
        total_sparc += avg_sparc
        n_robots += 1

        robot_info[robot] = {
            'speed': round(avg_speed, 4),
            'col_pct': round(max(100.0 * r[m]['col_violation_envs'] / est_pts_per_mode for m in modes), 3),
            'jl_pct': round(max(100.0 * r[m]['jl_violation_envs'] / est_pts_per_mode for m in modes), 3),
            'sparc': round(avg_sparc, 2),
        }

    avg_speed_all = total_speed / n_robots
    avg_sparc_all = total_sparc / n_robots

    # Fitness: negative speed (minimize = maximize speed)
    # + heavy penalty for exceeding violation threshold on any single mode
    # + SPARC penalty (SPARC is negative; more negative = less smooth)
    #   We penalize by adding sparc_weight * |avg_sparc| to fitness
    fitness = -avg_speed_all

    violation_excess = max(max_col_pct - args.max_violation_pct, 0) + \
                       max(max_jl_pct - args.max_violation_pct, 0)
    if violation_excess > 0:
        fitness += 10.0 * violation_excess  # strong penalty

    fitness += args.sparc_weight * abs(avg_sparc_all)

    info = {
        'avg_speed': round(avg_speed_all, 4),
        'max_col_pct': round(max_col_pct, 3),
        'max_jl_pct': round(max_jl_pct, 3),
        'avg_sparc': round(avg_sparc_all, 2),
        'robots': robot_info,
        'fitness': round(fitness, 6),
    }
    return candidate_idx, fitness, info

def evaluate_population(population):
    """Evaluate all candidates in the population in parallel."""
    n_candidates = population.shape[0]
    fitness = np.full(n_candidates, 1e6)
    infos = [None] * n_candidates

    # Decode all candidates
    decoded = [from_search_space(population[i]) for i in range(n_candidates)]

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(evaluate_candidate, i, decoded[i]): i
            for i in range(n_candidates)
        }
        for future in as_completed(futures):
            idx, f, info = future.result()
            fitness[idx] = f
            infos[idx] = info

    return fitness, infos

# Initial point in search space
init_values = np.array([p[4] for p in PARAMS])
x0 = to_search_space(init_values)

cma = CmaES(
    mean_init=x0,
    sigma_init=0.3,
    n=N_PARAMS,
    lambda_=args.pop_size,
    seed=42,
)

print(f"CMA-ES optimization: {N_PARAMS} params, pop={args.pop_size}, "
      f"max_violation={args.max_violation_pct}%", file=sys.stderr)
print(f"Parameters: {[p[0] for p in PARAMS]}", file=sys.stderr)
print(f"Initial values: {[f'{p[4]:.4g}' for p in PARAMS]}", file=sys.stderr)
print(f"Robots: {ROBOTS}", file=sys.stderr)
print(f"Batch size: {args.batch_size}, seed: {args.seed}, dynamic_walls: True, sparc_weight: {args.sparc_weight}", file=sys.stderr)
print(f"{'='*130}", file=sys.stderr)

best_f = float('inf')
best_values = init_values.copy()
best_info = None

for gen in range(args.max_iter):
    population = cma.ask()
    fitness, infos = evaluate_population(population)

    # Find best in this generation
    gen_best_idx = np.argmin(fitness)
    gen_best_f = fitness[gen_best_idx]
    gen_best_info = infos[gen_best_idx]
    gen_best_values = from_search_space(population[gen_best_idx])

    if gen_best_f < best_f:
        best_f = gen_best_f
        best_values = gen_best_values.copy()
        best_info = gen_best_info

    # Print generation summary
    feasible = (gen_best_info.get('max_col_pct', 999) <= args.max_violation_pct and
                gen_best_info.get('max_jl_pct', 999) <= args.max_violation_pct)
    marker = ' *' if gen_best_f <= best_f else ''
    print(f"gen {gen:3d}: f={gen_best_f:+.4f}  spd={gen_best_info.get('avg_speed', 0):.4f}  "
          f"col={gen_best_info.get('max_col_pct', 0):.2f}%  "
          f"jl={gen_best_info.get('max_jl_pct', 0):.2f}%  "
          f"sparc={gen_best_info.get('avg_sparc', 0):.1f}  "
          f"{'OK' if feasible else 'VIOL'}  sigma={cma.sigma:.3e}{marker}",
          file=sys.stderr)

    # Print per-robot detail for new best
    if gen_best_f <= best_f and gen_best_info.get('robots'):
        for rname, rinfo in gen_best_info['robots'].items():
            print(f"    {rname:<18} spd={rinfo['speed']:.4f}  "
                  f"col={rinfo['col_pct']:.3f}%  jl={rinfo['jl_pct']:.3f}%  "
                  f"sparc={rinfo.get('sparc', 0):.1f}",
                  file=sys.stderr)
        param_str = '  '.join(f'{PARAMS[i][0]}={gen_best_values[i]:.4g}'
                              for i in range(N_PARAMS))
        print(f"    params: {param_str}", file=sys.stderr)

    cma.tell(population, fitness)

    stop, reason = cma.should_stop(args.max_iter)
    if stop:
        print(f"\nStopped: {reason}", file=sys.stderr)
        break

# Final summary
print(f"\n{'='*130}", file=sys.stderr)
print(f"BEST RESULT (fitness={best_f:.6f}):", file=sys.stderr)
print(f"  avg_speed={best_info['avg_speed']:.4f}  "
      f"max_col={best_info['max_col_pct']:.3f}%  "
      f"max_jl={best_info['max_jl_pct']:.3f}%  "
      f"sparc={best_info.get('avg_sparc', 0):.2f}", file=sys.stderr)
print(f"\n  Parameters:", file=sys.stderr)
for i, (name, _, _, _, default, override_keys) in enumerate(PARAMS):
    print(f"    {name} ({' + '.join(override_keys)}): {best_values[i]:.6g}  (default: {default})", file=sys.stderr)
if best_info.get('robots'):
    print(f"\n  Per-robot:", file=sys.stderr)
    for rname, rinfo in best_info['robots'].items():
        print(f"    {rname:<18} spd={rinfo['speed']:.4f}  "
              f"col={rinfo['col_pct']:.3f}%  jl={rinfo['jl_pct']:.3f}%  "
              f"sparc={rinfo.get('sparc', 0):.1f}", file=sys.stderr)

# JSON output for programmatic use
result = {
    'best_fitness': best_f,
    'best_values': {PARAMS[i][0]: round(best_values[i], 6) for i in range(N_PARAMS)},
    'best_info': best_info,
    'generations': cma.g,
}
print(json.dumps(result, indent=2))
