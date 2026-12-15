#!/usr/bin/env python3
"""
A/B comparison: old pre-transformed mesh vs new query-time transform.
Both should produce identical signed distances for the same robot state.

Approach A (old): scale + transform mesh points at load time, query in world space
Approach B (new): scale mesh points only, transform query points at query time
"""

import sys
import torch
import numpy as np
import warp as wp

sys.path.insert(0, 'src')
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import (
    WorldMeshesModel, transform_single_mesh_points, scale_mesh_points
)
from fabrics_sim.fabric_terms.body_sphere_3d_repulsion import (
    BaseFabricRepulsion, eval_collision_response_func
)

device_int = 0
device = f'cuda:{device_int}'
initialize_warp(str(device_int))


def run_collision_query(object_mesh_id, object_transforms_warp,
                        sphere_positions, sphere_velocities,
                        sphere_radius, collision_matrix, batch_size, device):
    """Run collision response and return signed distances."""
    num_points = sphere_positions.shape[1]
    params = {
        'max_depth': 2.0, 'min_depth': 0.001, 'engage_depth': 0.5,
        'breakaway_depth': 0.0, 'metric_scalar': 1.0, 'velocity_gate': False,
        'velocity_gate_sharpness': 1000.0, 'velocity_gate_offset': 0.016,
    }

    repulsion = BaseFabricRepulsion(params, batch_size, sphere_radius,
                                    collision_matrix, device)

    # Build mesh_ids and indicator tensors
    mesh_ids = torch.zeros(batch_size, 1, dtype=torch.int64, device=device)
    mesh_indicator = torch.zeros(batch_size, 1, dtype=torch.int64, device=device)
    for b in range(batch_size):
        mesh_ids[b, 0] = object_mesh_id
        mesh_indicator[b, 0] = 1

    object_ids_wp = wp.from_torch(mesh_ids, dtype=wp.uint64)
    object_indicator_wp = wp.from_torch(mesh_indicator, dtype=wp.uint64)

    x_flat = sphere_positions.reshape(batch_size, num_points * 3)
    xd_flat = sphere_velocities.reshape(batch_size, num_points * 3)

    # Zero velocities: static obstacles, nothing moving. Required by the
    # calculate_response contract (no more identity/zero fallback).
    zero_vel = torch.zeros(batch_size, 1, 6, dtype=torch.float32, device=device)
    object_velocities_wp = wp.from_torch(zero_vel)

    repulsion.calculate_response(x_flat, xd_flat, object_ids_wp, object_indicator_wp,
                                 object_transforms_warp, object_velocities_wp)

    return repulsion.signed_distance.clone()


# ===========================================================================
# Setup: load a box mesh and define test poses
# ===========================================================================
from fabrics_sim.utils.path_utils import get_object_urdf_path
try:
    from urdfpy import URDF
except ImportError:
    raise ImportError("urdfpy is required")

object_name = 'box'
robot = URDF.load(get_object_urdf_path(object_name))
vertices_flat = []
faces_flat = []
for link in robot.links:
    for collision in link.collisions:
        if collision.geometry.mesh:
            for m in collision.geometry.mesh.meshes:
                for v in m.vertices:
                    vertices_flat.extend(np.array(v).tolist())
                for f in m.faces:
                    faces_flat.append(int(f[0]))
                    faces_flat.append(int(f[1]))
                    faces_flat.append(int(f[2]))
                break
            break
    if vertices_flat:
        break

batch_size = 4
num_points = 5

# Test object transforms — varying positions and rotations
import math
test_transforms = [
    wp.transform(p=(1.0, 0.0, 0.0), q=(0.0, 0.0, 0.0, 1.0)),               # +X, no rotation
    wp.transform(p=(0.0, 0.5, 0.3), q=(0.0, 0.0, 0.0, 1.0)),               # offset, no rotation
    wp.transform(p=(0.5, 0.5, 0.0), q=(0.0, 0.0, math.sin(math.pi/8), math.cos(math.pi/8))),  # 45deg Z
    wp.transform(p=(-0.3, 0.2, 0.8), q=(math.sin(math.pi/6), 0.0, 0.0, math.cos(math.pi/6))),  # 60deg X
]

test_scaling = wp.vec3(0.2, 0.3, 0.15)

# Random but deterministic sphere positions
torch.manual_seed(42)
sphere_pos = torch.randn(batch_size, num_points, 3, device=device) * 0.5
sphere_vel = torch.randn(batch_size, num_points, 3, device=device) * 0.1
sphere_radius = torch.zeros(batch_size, num_points, device=device)
collision_matrix = torch.zeros(num_points, num_points, dtype=torch.int64, device=device)

print(f"Testing {len(test_transforms)} transforms x {batch_size} batch x {num_points} spheres\n")

all_match = True

for ti, xform in enumerate(test_transforms):
    print(f"--- Transform {ti}: p={xform.p}, q={xform.q} ---")

    # ===== Approach A: Old way — pre-transform mesh points =====
    from fabrics_sim.utils.warp_compat import Mesh as WarpMesh
    mesh_a = WarpMesh(list(vertices_flat), list(faces_flat))
    mesh_a.finalize(device=device)
    source_points_a = wp.clone(mesh_a.mesh.points)

    num_mesh_pts = source_points_a.shape[0]
    wp.launch(kernel=transform_single_mesh_points,
              dim=num_mesh_pts,
              inputs=[source_points_a, xform, test_scaling],
              outputs=[mesh_a.mesh.points],
              device=device)
    mesh_a.mesh.refit()

    # Identity transforms for kernel (mesh already in world space)
    identity_tf = torch.tensor([[0., 0., 0., 0., 0., 0., 1.]], device=device)
    identity_transforms = wp.from_torch(identity_tf.expand(batch_size, 1, 7).contiguous())

    dist_a = run_collision_query(mesh_a.mesh.id, identity_transforms,
                                 sphere_pos, sphere_vel, sphere_radius,
                                 collision_matrix, batch_size, device)

    # ===== Approach B: New way — scale only, query-time transform =====
    mesh_b = WarpMesh(list(vertices_flat), list(faces_flat))
    mesh_b.finalize(device=device)
    source_points_b = wp.clone(mesh_b.mesh.points)

    wp.launch(kernel=scale_mesh_points,
              dim=num_mesh_pts,
              inputs=[source_points_b, test_scaling],
              outputs=[mesh_b.mesh.points],
              device=device)
    mesh_b.mesh.refit()

    # Pass the actual transform for query-time application (as float tensor)
    tf7 = torch.tensor([[xform.p[0], xform.p[1], xform.p[2],
                          xform.q[0], xform.q[1], xform.q[2], xform.q[3]]],
                        device=device)
    xform_transforms = wp.from_torch(tf7.expand(batch_size, 1, 7).contiguous())

    dist_b = run_collision_query(mesh_b.mesh.id, xform_transforms,
                                 sphere_pos, sphere_vel, sphere_radius,
                                 collision_matrix, batch_size, device)

    # ===== Compare =====
    diff = (dist_a - dist_b).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    print(f"  dist_a: {dist_a[0].tolist()}")
    print(f"  dist_b: {dist_b[0].tolist()}")
    print(f"  max_diff={max_diff:.8f}  mean_diff={mean_diff:.8f}")

    if max_diff > 1e-3:
        print(f"  *** MISMATCH! ***")
        # Show per-sphere detail
        for b in range(batch_size):
            for p in range(num_points):
                d = diff[b, p].item()
                if d > 1e-3:
                    print(f"    batch={b} sphere={p}: A={dist_a[b,p].item():.6f} B={dist_b[b,p].item():.6f} diff={d:.6f}")
        all_match = False
    else:
        print(f"  OK")

print(f"\n{'='*60}")
if all_match:
    print("All transforms match within tolerance.")
    sys.exit(0)
else:
    print("MISMATCHES FOUND — investigate and fix.")
    sys.exit(1)
