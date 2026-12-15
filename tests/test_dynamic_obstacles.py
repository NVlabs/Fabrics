#!/usr/bin/env python3
"""
Component tests for dynamic obstacle transforms in WorldMeshesModel.

Tests:
  1. Static world with query-time transforms produces correct collision distances
  2. set_transform changes collision distances as expected
  3. Per-environment transforms produce different results per batch element
  4. Moving an object away from the robot eliminates collisions
  5. Identity transform matches zero-transform baseline

Usage:
  conda run -n isaaclab_main_dextrah python tests/test_dynamic_obstacles.py
"""

import sys
import torch
import numpy as np
import warp as wp

sys.path.insert(0, 'src')
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel
from fabrics_sim.fabric_terms.body_sphere_3d_repulsion import (
    BaseFabricRepulsion, eval_collision_response_func
)

device_int = 0
device = f'cuda:{device_int}'
initialize_warp(str(device_int))

PASS = 0
FAIL = 0

def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  PASS: {name}")
    else:
        FAIL += 1
        print(f"  FAIL: {name} {detail}")


def get_signed_distance(world_model, sphere_positions, sphere_velocities,
                        sphere_radius, collision_matrix, batch_size, device):
    """Run collision response and return signed sphere distances as torch tensor."""
    num_points = sphere_positions.shape[1]
    params = {
        'max_depth': 2.0,
        'min_depth': 0.001,
        'engage_depth': 0.5,
        'breakaway_depth': 0.0,
        'metric_scalar': 1.0,
        'velocity_gate': False,
        'velocity_gate_sharpness': 1000.0,
        'velocity_gate_offset': 0.016,
    }

    repulsion = BaseFabricRepulsion(params, batch_size, sphere_radius,
                                    collision_matrix, device)

    object_ids, object_indicator, object_transforms, object_velocities = world_model.get_object_ids()

    x_flat = sphere_positions.reshape(batch_size, num_points * 3)
    xd_flat = sphere_velocities.reshape(batch_size, num_points * 3)

    repulsion.calculate_response(x_flat, xd_flat, object_ids, object_indicator,
                                 object_transforms, object_velocities)

    return repulsion.signed_distance.clone()


# ===========================================================================
# Test 1: Static world — object at known position, sphere at known position
# ===========================================================================
print("\n=== Test 1: Static world with known geometry ===")

batch_size = 2
num_points = 1

# Create a world with a box at position (1, 0, 0)
world_dict = {
    'test_box': {
        'type': 'box',
        'transform': '1.0 0.0 0.0 0.0 0.0 0.0 1.0',  # position (1,0,0), identity rotation
        'scaling': '0.1 0.1 0.1',
        'env_index': 'all',
    }
}

world = WorldMeshesModel(batch_size=batch_size, max_objects_per_env=5,
                         device=device, world_dict=world_dict)

# Place sphere at origin — should be ~1.0m from the box center (minus box half-extent 0.1)
sphere_pos = torch.zeros(batch_size, num_points, 3, device=device)
sphere_vel = torch.zeros(batch_size, num_points, 3, device=device)
sphere_radius = torch.zeros(batch_size, num_points, device=device)
collision_matrix = torch.zeros(num_points, num_points, dtype=torch.int64, device=device)

dist = get_signed_distance(world, sphere_pos, sphere_vel, sphere_radius,
                           collision_matrix, batch_size, device)

check("Sphere at origin detects box at (1,0,0)",
      dist[0, 0].item() < 2.0 and dist[0, 0].item() > 0.0,
      f"dist={dist[0,0].item():.4f}")

check("Distance is approximately 0.9 (1.0 - half box extent 0.1)",
      abs(dist[0, 0].item() - 0.9) < 0.15,
      f"dist={dist[0,0].item():.4f}, expected ~0.9")

check("Both batch elements have same distance (same transform for all envs)",
      abs(dist[0, 0].item() - dist[1, 0].item()) < 1e-4,
      f"dist[0]={dist[0,0].item():.4f}, dist[1]={dist[1,0].item():.4f}")


# ===========================================================================
# Test 2: set_transform moves object, changes distance
# ===========================================================================
print("\n=== Test 2: set_transform changes collision distance ===")

dist_before = dist.clone()

# Move box closer: from (1,0,0) to (0.5, 0, 0)
world.set_transform('test_box', 'all',
                     position=(0.5, 0.0, 0.0),
                     quaternion=(0.0, 0.0, 0.0, 1.0))

dist_after = get_signed_distance(world, sphere_pos, sphere_vel, sphere_radius,
                                 collision_matrix, batch_size, device)

check("Distance decreased after moving box closer",
      dist_after[0, 0].item() < dist_before[0, 0].item(),
      f"before={dist_before[0,0].item():.4f}, after={dist_after[0,0].item():.4f}")

check("New distance is approximately 0.4 (0.5 - 0.1)",
      abs(dist_after[0, 0].item() - 0.4) < 0.15,
      f"dist={dist_after[0,0].item():.4f}, expected ~0.4")


# ===========================================================================
# Test 3: Per-environment transforms
# ===========================================================================
print("\n=== Test 3: Per-environment transforms ===")

# Move box to different positions per environment
# Env 0: box at (0.3, 0, 0) — close
# Env 1: box at (2.0, 0, 0) — far (beyond max_depth, no hit)
world.set_transform('test_box', 0,
                     position=(0.3, 0.0, 0.0),
                     quaternion=(0.0, 0.0, 0.0, 1.0))
world.set_transform('test_box', 1,
                     position=(1.5, 0.0, 0.0),
                     quaternion=(0.0, 0.0, 0.0, 1.0))

dist_per_env = get_signed_distance(world, sphere_pos, sphere_vel, sphere_radius,
                                   collision_matrix, batch_size, device)

check("Env 0 (box at 0.3) has smaller distance than env 1 (box at 1.5)",
      dist_per_env[0, 0].item() < dist_per_env[1, 0].item(),
      f"env0={dist_per_env[0,0].item():.4f}, env1={dist_per_env[1,0].item():.4f}")

check("Env 0 distance is approximately 0.2 (0.3 - 0.1)",
      abs(dist_per_env[0, 0].item() - 0.2) < 0.15,
      f"dist={dist_per_env[0,0].item():.4f}, expected ~0.2")


# ===========================================================================
# Test 4: Moving object far away eliminates collision detection
# ===========================================================================
print("\n=== Test 4: Moving object far away ===")

world.set_transform('test_box', 'all',
                     position=(10.0, 0.0, 0.0),
                     quaternion=(0.0, 0.0, 0.0, 1.0))

dist_far = get_signed_distance(world, sphere_pos, sphere_vel, sphere_radius,
                                collision_matrix, batch_size, device)

# Distance should be at the init value (1e6) since object is beyond max_depth
check("Object at 10m gives large distance (beyond max_depth query range)",
      dist_far[0, 0].item() > 5.0,
      f"dist={dist_far[0,0].item():.4f}")


# ===========================================================================
# Test 5: Rotated object changes closest surface
# ===========================================================================
print("\n=== Test 5: Rotated object ===")

# Place box at (0.5, 0, 0) with identity rotation
world.set_transform('test_box', 'all',
                     position=(0.5, 0.0, 0.0),
                     quaternion=(0.0, 0.0, 0.0, 1.0))

dist_no_rot = get_signed_distance(world, sphere_pos, sphere_vel, sphere_radius,
                                   collision_matrix, batch_size, device)

# Rotate 45 degrees around Z axis: quat = (0, 0, sin(22.5deg), cos(22.5deg))
import math
angle = math.pi / 4
qz = math.sin(angle / 2)
qw = math.cos(angle / 2)
world.set_transform('test_box', 'all',
                     position=(0.5, 0.0, 0.0),
                     quaternion=(0.0, 0.0, qz, qw))

dist_rot = get_signed_distance(world, sphere_pos, sphere_vel, sphere_radius,
                                collision_matrix, batch_size, device)

check("Rotated box gives different distance than unrotated",
      abs(dist_no_rot[0, 0].item() - dist_rot[0, 0].item()) > 0.001,
      f"no_rot={dist_no_rot[0,0].item():.4f}, rot={dist_rot[0,0].item():.4f}")


# ===========================================================================
# Test 6: Contract — None for transforms/velocities raises ValueError.
# The old "None defaults to identity" behavior was a silent footgun that made
# YAML-declared object poses collapse to the origin. Callers must now pass
# world.get_mesh_transforms() / world.get_mesh_velocities() explicitly.
# ===========================================================================
print("\n=== Test 6: None for object_transforms raises (new contract) ===")

params = {
    'max_depth': 2.0, 'min_depth': 0.001, 'engage_depth': 0.5,
    'breakaway_depth': 0.0, 'metric_scalar': 1.0, 'velocity_gate': False,
    'velocity_gate_sharpness': 1000.0, 'velocity_gate_offset': 0.016,
}
repulsion = BaseFabricRepulsion(params, batch_size, sphere_radius,
                                collision_matrix, device)
object_ids, object_indicator, object_transforms, object_velocities = world.get_object_ids()
x_flat = sphere_pos.reshape(batch_size, num_points * 3)
xd_flat = sphere_vel.reshape(batch_size, num_points * 3)

raised = False
try:
    repulsion.calculate_response(x_flat, xd_flat, object_ids, object_indicator,
                                 None, object_velocities)
except ValueError as e:
    raised = "object_transforms is required" in str(e)
check("calculate_response(object_transforms=None) raises ValueError", raised,
      "identity-transform fallback should have been removed")

raised2 = False
try:
    repulsion.calculate_response(x_flat, xd_flat, object_ids, object_indicator,
                                 object_transforms, None)
except ValueError as e:
    raised2 = "object_velocities is required" in str(e)
check("calculate_response(object_velocities=None) raises ValueError", raised2,
      "zero-velocity fallback should have been removed")


# ===========================================================================
# Summary
# ===========================================================================
print(f"\n{'='*60}")
print(f"Results: {PASS} passed, {FAIL} failed out of {PASS + FAIL} checks")
if FAIL > 0:
    print("SOME TESTS FAILED!")
    sys.exit(1)
else:
    print("All tests passed.")
    sys.exit(0)
