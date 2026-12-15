# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Automatic collision sphere generation for robot link meshes.

Two methods are available:

1. ``generate_collision_spheres`` — physics-based (farthest-point seeding +
   inflation dynamics).  Fast but requires manual gain tuning.

2. ``generate_collision_spheres_cmaes`` — CMA-ES black-box optimization.
   Jointly optimizes sphere positions and radii to maximize interior volume
   coverage while respecting a padded mesh boundary.  Slower but produces
   consistently good results without manual tuning.

Usage (CMA-ES, recommended)::

    python -m fabrics_sim.utils.sphere_gen mesh.stl \\
        --min_spheres 5 --max_spheres 12 --padding 0.004 --verbose
"""

import math
import numpy as np
import trimesh
from scipy.ndimage import distance_transform_edt
from scipy.interpolate import RegularGridInterpolator

from fabrics_sim.utils.cmaes import CmaES


# ---------------------------------------------------------------------------
# Mesh preprocessing (shared by both methods)
# ---------------------------------------------------------------------------

def _preprocess_mesh(mesh_path, pitch, convex_hull=False):
    """Load mesh, ensure watertightness, voxelize, compute distance field.

    :param convex_hull: if True, use the convex hull of the mesh (always
        watertight, fewer faces, avoids expensive repair paths).
    :return: (vox_filled, dist, dist_interp, interior_coords, interior_dist,
              bbox_lo, bbox_hi)
    """
    mesh = trimesh.load(mesh_path)
    mesh = mesh.process(validate=True)

    if convex_hull:
        mesh = mesh.convex_hull
    else:
        if not mesh.is_watertight:
            mesh.fill_holes()
        if not mesh.is_watertight:
            vox_repair = mesh.voxelized(pitch).fill()
            mesh = vox_repair.marching_cubes

    vox = mesh.voxelized(pitch)
    vox_filled = vox.fill()
    occupancy = vox_filled.matrix.astype(bool)

    dist = distance_transform_edt(occupancy) * pitch

    grid_axes = [np.arange(s) * pitch for s in dist.shape]
    dist_interp = RegularGridInterpolator(
        grid_axes, dist, method='linear', bounds_error=False, fill_value=0.0)

    interior_indices = np.argwhere(occupancy)
    interior_coords = interior_indices * pitch
    interior_dist = dist[occupancy]

    bbox_lo = np.zeros(3)
    bbox_hi = np.array([(dist.shape[ax] - 1) * pitch for ax in range(3)])

    return vox_filled, dist, dist_interp, interior_coords, interior_dist, bbox_lo, bbox_hi


# ---------------------------------------------------------------------------
# Farthest-point seeding (shared)
# ---------------------------------------------------------------------------

def _farthest_point_seed(interior_coords, interior_dist, K, min_radius):
    """Pure farthest-point sampling on interior voxels.

    :return: np.ndarray (4*K,) flattened [cx1,cy1,cz1,r1, ...]
    """
    N = len(interior_coords)
    seed_indices = [int(np.argmax(interior_dist))]

    for _ in range(1, K):
        seed_coords = interior_coords[seed_indices]
        dists_to_seeds = np.linalg.norm(
            interior_coords[:, None, :] - seed_coords[None, :, :], axis=2)
        min_dist_to_any = dists_to_seeds.min(axis=1)
        best = int(np.argmax(min_dist_to_any))
        if interior_dist[best] < min_radius:
            seed_indices.append(seed_indices[-1])
        else:
            seed_indices.append(best)

    x0 = np.zeros(4 * K)
    for k in range(K):
        idx = seed_indices[k]
        x0[4 * k: 4 * k + 3] = interior_coords[idx]
        x0[4 * k + 3] = max(interior_dist[idx], min_radius)

    return x0


# ---------------------------------------------------------------------------
# CMA-ES objective
# ---------------------------------------------------------------------------

class SphereFitObjective:
    """Fitness function for CMA-ES sphere fitting.

    cost = w_violation * max_boundary_violation
         + w_coverage * (1 - coverage_fraction)
         + w_penalty  * constraint_violations        (Eq 64 from CMA-ES tutorial)
    """

    MAX_COVERAGE_VOXELS = 5000

    def __init__(self, dist_interp, interior_coords, interior_dist,
                 bbox_lo, bbox_hi, K, padding, min_radius,
                 w_violation=1000.0, w_coverage=1.0, w_penalty=1e4):
        self.dist_interp = dist_interp
        self.bbox_lo = bbox_lo
        self.bbox_hi = bbox_hi
        self.K = K
        self.padding = padding
        self.min_radius = min_radius
        self.w_violation = w_violation
        self.w_coverage = w_coverage
        self.w_penalty = w_penalty

        # Subsample interior voxels for coverage computation
        if len(interior_coords) > self.MAX_COVERAGE_VOXELS:
            rng = np.random.default_rng(seed=42)
            idx = rng.choice(len(interior_coords), self.MAX_COVERAGE_VOXELS, replace=False)
            self.cov_coords = interior_coords[idx]
        else:
            self.cov_coords = interior_coords

    def __call__(self, population):
        """Evaluate the population.

        :param population: np.ndarray (lambda_, 4*K)
        :return: np.ndarray (lambda_,)
        """
        lambda_ = population.shape[0]
        costs = np.empty(lambda_)

        for i in range(lambda_):
            costs[i] = self._eval_one(population[i])

        return costs

    def _eval_one(self, x):
        centers = x.reshape(self.K, 4)[:, :3]  # (K, 3)
        radii = x.reshape(self.K, 4)[:, 3]     # (K,)

        # --- Constraint penalty (Eq 64) ---
        penalty = 0.0

        # Negative-radius penalty
        neg_r = np.maximum(0, self.min_radius - radii)
        penalty += np.sum(neg_r ** 2)

        # Out-of-bounds penalty
        below = np.maximum(0, self.bbox_lo - centers)
        above = np.maximum(0, centers - self.bbox_hi)
        penalty += np.sum(below ** 2) + np.sum(above ** 2)

        # --- Boundary violation ---
        inscribed = np.array([
            self.dist_interp(c.reshape(1, 3))[0] for c in centers])
        allowed = inscribed + self.padding
        violations = np.maximum(0, radii - allowed)
        max_violation = violations.max() if len(violations) > 0 else 0.0

        # --- Volume coverage ---
        diffs = self.cov_coords[:, None, :] - centers[None, :, :]  # (N, K, 3)
        dists_sq = np.sum(diffs ** 2, axis=2)                       # (N, K)
        covered = np.any(dists_sq <= radii ** 2, axis=1)
        coverage = np.mean(covered)

        return (self.w_violation * max_violation
                + self.w_coverage * (1.0 - coverage)
                + self.w_penalty * penalty)


# ---------------------------------------------------------------------------
# CMA-ES based sphere generation
# ---------------------------------------------------------------------------

def generate_collision_spheres_cmaes(
    mesh_path,
    min_spheres=1,
    max_spheres=5,
    pitch=0.002,
    min_radius=0.002,
    padding=0.0,
    max_generations=300,
    population_size=None,
    w_violation=1000.0,
    w_coverage=1.0,
    sigma_fraction=0.1,
    seed=None,
    verbose=False,
    convex_hull=False,
):
    """Generate collision spheres using CMA-ES optimization.

    Runs a separate CMA-ES for each K in [min_spheres, max_spheres] and
    returns the sphere set with the lowest cost.

    :return: list of (center_xyz, radius) tuples in mesh world coordinates
    """
    (vox_filled, dist, dist_interp, interior_coords, interior_dist,
     bbox_lo, bbox_hi) = _preprocess_mesh(mesh_path, pitch, convex_hull=convex_hull)

    if len(interior_coords) == 0:
        return []

    sigma_init = np.linalg.norm(bbox_hi - bbox_lo) * sigma_fraction
    origin = vox_filled.translation

    best_result = None
    best_cost = float('inf')
    best_K = 0

    for K in range(min_spheres, max_spheres + 1):
        if verbose:
            print(f"\n=== K={K} spheres ===", flush=True)

        n_dim = 4 * K
        x0 = _farthest_point_seed(interior_coords, interior_dist, K, min_radius)

        objective = SphereFitObjective(
            dist_interp, interior_coords, interior_dist,
            bbox_lo, bbox_hi, K, padding, min_radius,
            w_violation, w_coverage)

        cma = CmaES(
            mean_init=x0,
            sigma_init=sigma_init,
            n=n_dim,
            lambda_=population_size,
            seed=seed)

        result = cma.optimize(
            objective_fn=objective,
            max_iter=max_generations,
            tol_fun=1e-10,
            tol_x=pitch * 0.01,
            verbose=verbose)

        if verbose:
            print(f"  K={K}: cost={result['f_best']:.6f}  "
                  f"gens={result['generations']}  stop={result['stop_reason']}",
                  flush=True)

        if result['f_best'] < best_cost:
            best_cost = result['f_best']
            best_result = result
            best_K = K

    # Extract best solution
    x_best = best_result['x_best']
    centers_grid = x_best.reshape(best_K, 4)[:, :3]
    radii = x_best.reshape(best_K, 4)[:, 3]
    radii = np.maximum(radii, min_radius)

    # Diagnostics: per-sphere boundary analysis
    if verbose:
        print(f"\n--- Boundary diagnostics (best K={best_K}) ---", flush=True)
        for k in range(best_K):
            inscribed = dist_interp(centers_grid[k].reshape(1, 3))[0]
            allowed = inscribed + padding
            violation = max(0, radii[k] - allowed)
            overshoot = radii[k] - inscribed  # positive = extends beyond mesh surface
            print(f"  sphere{k+1}: radius={radii[k]:.5f}  "
                  f"inscribed={inscribed:.5f}  "
                  f"allowed={allowed:.5f}  "
                  f"violation={violation:.5f}  "
                  f"overshoot={overshoot:.5f}", flush=True)

    # Convert to mesh world coordinates
    spheres = [(centers_grid[k] + origin, radii[k]) for k in range(best_K)]

    # Prune spheres fully contained within another
    pruned = []
    for i, (ci, ri) in enumerate(spheres):
        keep = True
        for j, (cj, rj) in enumerate(spheres):
            if i == j:
                continue
            if np.linalg.norm(ci - cj) + ri <= rj:
                keep = False
                break
        if keep:
            pruned.append((ci, ri))

    return sorted(pruned, key=lambda s: -s[1])


# ---------------------------------------------------------------------------
# URDF / YAML helpers
# ---------------------------------------------------------------------------

def write_urdf_spheres(spheres, parent_link, output_path):
    """Write URDF XML snippet for collision spheres.

    Generates <link> and <joint> elements matching the pattern used in
    rizon4s_collision_spheres.urdf.
    """
    lines = [
        '<?xml version="1.0"?>',
        f'<robot name="{parent_link}_spheres" '
        f'xmlns:xacro="http://www.ros.org/wiki/xacro">',
        '',
    ]
    for i, (center, _radius) in enumerate(spheres):
        num = i + 1
        link = f"{parent_link}_sphere{num}"
        joint = f"{parent_link}_joint_sphere{num}"
        lines += [
            f'  <link name="{link}"/>',
            f'  <joint name="{joint}" type="fixed">',
            f'    <parent link="{parent_link}"/>',
            f'    <child link="{link}"/>',
            f'    <origin rpy="0 0 0" '
            f'xyz="{center[0]:.5f} {center[1]:.5f} {center[2]:.5f}"/>',
            f'    <axis xyz="0 0 1"/>',
            f'  </joint>',
            '',
        ]
    lines.append('</robot>')

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))


def print_yaml_entries(spheres, parent_link):
    """Print YAML-compatible frame and radii entries."""
    frames = [f"{parent_link}_sphere{i + 1}" for i in range(len(spheres))]
    radii = [r for _, r in spheres]

    print("collision_sphere_frames:")
    print('  ["' + '", "'.join(frames) + '"]')
    print("collision_sphere_radii:")
    print('  [' + ', '.join(f'{r:.4f}' for r in radii) + ']')


# ---------------------------------------------------------------------------
# Legacy physics-based method (kept for backward compatibility)
# ---------------------------------------------------------------------------

def generate_collision_spheres(
    mesh_path,
    max_spheres=5,
    pitch=0.002,
    min_radius=0.002,
    padding=0.0,
    refine_iters=500,
    growth_pressure=0.002,
    barrier_gain=80.0,
    spring_gain=0.02,
    pos_step=0.3,
    radius_step=0.3,
    convex_hull=False,
):
    """Generate collision spheres using farthest-point seeding +
    physics-based inflation (legacy method).

    See ``generate_collision_spheres_cmaes`` for the recommended CMA-ES
    alternative.
    """
    (vox_filled, dist, dist_interp, interior_coords, interior_dist,
     bbox_lo, bbox_hi) = _preprocess_mesh(mesh_path, pitch, convex_hull=convex_hull)

    N = len(interior_coords)
    if N == 0:
        return []

    grad = np.gradient(dist, pitch)
    grid_axes = [np.arange(s) * pitch for s in dist.shape]
    grad_interp = [
        RegularGridInterpolator(
            grid_axes, g, method='linear', bounds_error=False, fill_value=0.0)
        for g in grad
    ]

    # Farthest-point seeding
    x0 = _farthest_point_seed(interior_coords, interior_dist, max_spheres, min_radius)
    K = max_spheres
    centers = x0.reshape(K, 4)[:, :3].copy()
    radii = x0.reshape(K, 4)[:, 3].copy()

    max_pos_disp = pitch * 2
    max_radius_disp = pitch * 1

    for _iteration in range(refine_iters):
        inscribed = np.array([
            dist_interp(c.reshape(1, 3))[0] for c in centers])
        allowed_radii = inscribed + padding

        pos_forces = np.zeros_like(centers)
        radius_forces = np.zeros(K)

        for i in range(K):
            radius_forces[i] += growth_pressure

            margin = allowed_radii[i] - radii[i]
            if margin < 0:
                violation = -margin
                barrier_force = barrier_gain * violation / max(
                    allowed_radii[i], pitch * 0.5)
                radius_forces[i] -= barrier_force
                grad_at = np.array([
                    g(centers[i].reshape(1, 3))[0] for g in grad_interp])
                gn = np.linalg.norm(grad_at)
                if gn > 1e-10:
                    pos_forces[i] += barrier_force * grad_at / gn

            for j in range(K):
                if i == j:
                    continue
                diff = centers[i] - centers[j]
                d = np.linalg.norm(diff)
                if d < 1e-10:
                    continue
                overlap = (radii[i] + radii[j]) - d
                if overlap > 0:
                    direction = diff / d
                    pos_forces[i] += spring_gain * overlap * direction
                    radius_forces[i] -= spring_gain * overlap * 0.5

        pos_disp = pos_step * pos_forces
        norms = np.linalg.norm(pos_disp, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        pos_disp = np.where(norms > max_pos_disp,
                            pos_disp * max_pos_disp / norms, pos_disp)
        centers += pos_disp

        radius_disp = radius_step * radius_forces
        radius_disp = np.clip(radius_disp, -max_radius_disp, max_radius_disp)
        radii += radius_disp
        radii = np.maximum(radii, min_radius)

        for ax in range(3):
            centers[:, ax] = np.clip(
                centers[:, ax], 0, (dist.shape[ax] - 1) * pitch)

        if (np.max(np.abs(pos_disp)) < pitch * 0.05 and
                np.max(np.abs(radius_disp)) < pitch * 0.05):
            break

    origin = vox_filled.translation
    world_centers = [(centers[k] + origin, radii[k]) for k in range(K)]

    pruned = []
    for i, (ci, ri) in enumerate(world_centers):
        keep = True
        for j, (cj, rj) in enumerate(world_centers):
            if i == j:
                continue
            if np.linalg.norm(ci - cj) + ri <= rj:
                keep = False
                break
        if keep:
            pruned.append((ci, ri))

    return sorted(pruned, key=lambda s: -s[1])[:max_spheres]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate collision spheres for a mesh using CMA-ES.")
    parser.add_argument("mesh_path", help="Path to the mesh file")
    parser.add_argument("--min_spheres", type=int, default=1,
                        help="Minimum number of spheres to try")
    parser.add_argument("--max_spheres", type=int, default=5,
                        help="Maximum number of spheres to try")
    parser.add_argument("--pitch", type=float, default=0.002,
                        help="Voxel pitch in meters")
    parser.add_argument("--min_radius", type=float, default=0.002,
                        help="Minimum sphere radius")
    parser.add_argument("--padding", type=float, default=0.0,
                        help="Allowed padding beyond mesh surface")
    parser.add_argument("--max_generations", type=int, default=300,
                        help="Max CMA-ES generations per K")
    parser.add_argument("--population_size", type=int, default=None,
                        help="CMA-ES population size (default: auto)")
    parser.add_argument("--w_violation", type=float, default=1000.0,
                        help="Weight for surface violation cost")
    parser.add_argument("--w_coverage", type=float, default=1.0,
                        help="Weight for volume coverage cost")
    parser.add_argument("--sigma_fraction", type=float, default=0.1,
                        help="Initial sigma as fraction of bbox diagonal")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed")
    parser.add_argument("--verbose", action="store_true",
                        help="Print optimization progress")
    parser.add_argument("--output_urdf", type=str, default=None,
                        help="Write URDF snippet to this file")
    parser.add_argument("--link_name", type=str, default=None,
                        help="Parent link name (required with --output_urdf)")
    parser.add_argument("--legacy", action="store_true",
                        help="Use legacy physics-based method instead of CMA-ES")
    parser.add_argument("--convex_hull", action="store_true",
                        help="Use convex hull of mesh (avoids watertight repair, "
                             "fewer faces, lower memory)")
    args = parser.parse_args()

    if args.legacy:
        spheres = generate_collision_spheres(
            args.mesh_path,
            max_spheres=args.max_spheres,
            pitch=args.pitch,
            min_radius=args.min_radius,
            padding=args.padding,
            convex_hull=args.convex_hull)
    else:
        spheres = generate_collision_spheres_cmaes(
            args.mesh_path,
            min_spheres=args.min_spheres,
            max_spheres=args.max_spheres,
            pitch=args.pitch,
            min_radius=args.min_radius,
            padding=args.padding,
            max_generations=args.max_generations,
            population_size=args.population_size,
            w_violation=args.w_violation,
            w_coverage=args.w_coverage,
            sigma_fraction=args.sigma_fraction,
            seed=args.seed,
            verbose=args.verbose,
            convex_hull=args.convex_hull)

    print(f"\nGenerated {len(spheres)} spheres:")
    for i, (c, r) in enumerate(spheres):
        print(f"  sphere{i + 1}: center=({c[0]:.5f}, {c[1]:.5f}, {c[2]:.5f}), "
              f"radius={r:.5f}")

    if args.link_name:
        print()
        print_yaml_entries(spheres, args.link_name)

    if args.output_urdf:
        if not args.link_name:
            print("ERROR: --link_name required with --output_urdf")
        else:
            write_urdf_spheres(spheres, args.link_name, args.output_urdf)
            print(f"\nURDF written to {args.output_urdf}")
