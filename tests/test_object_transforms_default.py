#!/usr/bin/env python3
"""
Confirm the YAML-pose contract on ``BaseFabricRepulsion.calculate_response``.

The fabric used to default ``object_transforms=None`` → identity, silently
ignoring YAML-declared object poses. That "footgun" is gone: calculate_response
now REQUIRES both ``object_transforms`` and ``object_velocities``, and the
canonical wiring is:

    ids, ind, tf, vel = world.get_object_ids()
    fabric.calculate_response(..., ids, ind, tf, vel)

This test verifies:

  1. YAML poses ARE baked into ``world.mesh_transforms`` at construction
     (via ``add_object``).
  2. Passing ``world.get_mesh_transforms()`` + ``world.get_mesh_velocities()``
     through correctly collides against the YAML-declared pose — a query
     sphere at the YAML position is INSIDE, at the origin is OUTSIDE.
  3. Passing ``None`` for either tensor raises a clear ``ValueError`` (the
     old identity fallback has been removed).
  4. An empty world (``world_filename=None``) threaded through with
     ``get_object_ids()`` runs cleanly with all-zero signed-distance
     reports (no collision ever fires, because every slot's indicator=0).
"""
import sys

import numpy as np
import torch
import warp as wp

sys.path.insert(0, 'src')
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel
from fabrics_sim.fabric_terms.body_sphere_3d_repulsion import BaseFabricRepulsion

device_int = 0
device = f'cuda:{device_int}'
initialize_warp(str(device_int))


def unit_cube():
    v = np.array([
        [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
        [-0.5, -0.5,  0.5], [0.5, -0.5,  0.5], [0.5, 0.5,  0.5], [-0.5, 0.5,  0.5],
    ], dtype=np.float32)
    f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3],
    ], dtype=np.int32)
    return v, f


PARAMS = {
    'max_depth': 5.0, 'min_depth': 0.001, 'engage_depth': 0.5,
    'breakaway_depth': 0.0, 'metric_scalar': 1.0,
    'velocity_gate': False, 'velocity_gate_sharpness': 1000.0,
    'velocity_gate_offset': 0.016,
}


def build_repulsion(batch_size, num_points):
    sphere_radius = torch.full((batch_size, num_points), 0.01,
                               dtype=torch.float32, device=device)
    collision_matrix = torch.zeros(num_points, num_points,
                                   dtype=torch.int64, device=device)
    return BaseFabricRepulsion(PARAMS, batch_size, sphere_radius,
                               collision_matrix, device)


def sd_at(repulsion, sphere_xyz, object_ids_wp, object_indicator_wp,
          object_transforms_wp, object_velocities_wp):
    B = repulsion.allocated_data['batch_size']
    x = torch.tensor(sphere_xyz, dtype=torch.float32, device=device).reshape(1, 3)
    xd = torch.zeros_like(x)
    repulsion.calculate_response(
        x.reshape(B, 3), xd.reshape(B, 3),
        object_ids_wp, object_indicator_wp,
        object_transforms_wp, object_velocities_wp)
    return repulsion.signed_distance[0, 0].item()


# ============================================================================
# Test 1: YAML pose baked into world.mesh_transforms at construction
# ============================================================================
print("\n[Test 1] YAML pose baked into world.mesh_transforms")
batch_size = 1
yaml_pos = (1.5, 0.0, 0.0)
world = WorldMeshesModel(
    batch_size=batch_size, max_objects_per_env=4, device=device,
    world_filename=None, world_dt=1.0 / 60.0, num_dynamic_slots=0)
v, f = unit_cube()
gid = world.geometry_registry.register_from_trimesh(v, f)
world.add_object("wall", gid,
                 wp.transform(p=yaml_pos, q=(0.0, 0.0, 0.0, 1.0)),
                 env_index='all')
slot = dict(world._object_slot_map["wall"])[0]
baked = world.mesh_transforms[0, slot, :3].detach().cpu().numpy()
np.testing.assert_allclose(baked, yaml_pos, atol=1e-6)
print(f"  world.mesh_transforms[0, {slot}, :3] = {baked} — OK")

# ============================================================================
# Test 2: Passing world tensors → YAML pose respected (correct behavior)
# ============================================================================
print("\n[Test 2] Passing world.get_object_ids() honors YAML pose")
object_ids_wp, object_indicator_wp, object_tf_wp, object_vel_wp = \
    world.get_object_ids()

repulsion = build_repulsion(batch_size, num_points=1)
sd_origin = sd_at(repulsion, (0.0, 0.0, 0.0), object_ids_wp, object_indicator_wp,
                  object_tf_wp, object_vel_wp)
sd_yaml = sd_at(repulsion, (1.5, 0.0, 0.0), object_ids_wp, object_indicator_wp,
                object_tf_wp, object_vel_wp)

print(f"  sphere at (0, 0, 0)   → sd = {sd_origin:+.3f}  (expect OUTSIDE: > 0)")
print(f"  sphere at (1.5, 0, 0) → sd = {sd_yaml:+.3f}  (expect INSIDE:  < 0)")
assert sd_origin > 0, f"origin should be OUTSIDE cube at YAML pose; got {sd_origin}"
assert sd_yaml < 0, f"YAML pose should be INSIDE cube; got {sd_yaml}"
print("  YAML pose honored — OK")

# ============================================================================
# Test 3: Passing None for either arg raises ValueError
# ============================================================================
print("\n[Test 3] None for object_transforms / object_velocities raises")
x = torch.zeros(1, 3, dtype=torch.float32, device=device)
xd = torch.zeros_like(x)
repulsion_3 = build_repulsion(batch_size, num_points=1)
try:
    repulsion_3.calculate_response(
        x, xd, object_ids_wp, object_indicator_wp,
        object_transforms=None, object_velocities=object_vel_wp)
    assert False, "expected ValueError for None transforms"
except ValueError as e:
    assert "object_transforms is required" in str(e)
    assert "world.get_mesh_transforms()" in str(e)
print(f"  object_transforms=None → ValueError — OK")

try:
    repulsion_3.calculate_response(
        x, xd, object_ids_wp, object_indicator_wp,
        object_transforms=object_tf_wp, object_velocities=None)
    assert False, "expected ValueError for None velocities"
except ValueError as e:
    assert "object_velocities is required" in str(e)
    assert "world.get_mesh_velocities()" in str(e)
print(f"  object_velocities=None → ValueError — OK")

# ============================================================================
# Test 4: Empty world (world_filename=None, no add_object) is benign
# ============================================================================
print("\n[Test 4] Empty world — no collision ever fires")
empty_world = WorldMeshesModel(
    batch_size=batch_size, max_objects_per_env=1, device=device,
    world_filename=None, world_dt=1.0 / 60.0, num_dynamic_slots=0)
# All indicators are 0 by default → kernel gate skips every slot.
assert (empty_world.mesh_indicator == 0).all(), \
    "empty world should have all-zero mesh_indicator"

e_ids, e_ind, e_tf, e_vel = empty_world.get_object_ids()
repulsion_4 = build_repulsion(batch_size, num_points=1)
# Query at a bunch of places — should all report max_depth sentinel (no collision).
for xyz in [(0, 0, 0), (1.5, 0, 0), (-3, 2, 1)]:
    sd = sd_at(repulsion_4, xyz, e_ids, e_ind, e_tf, e_vel)
    # Empty world: no mesh to collide with. Kernel writes max_depth when
    # indicator=0 is hit for all slots. Exact sentinel isn't contractual;
    # what matters is that nothing is reported as "in collision" (sd < 0).
    assert sd > 0, f"empty world should never report collision; got sd={sd} at {xyz}"
    print(f"  sphere at {xyz}: sd = {sd:+.3f} (no collision — OK)")

print("\nAll object-transforms-contract tests passed.")
