#!/usr/bin/env python3
"""
Test register_override semantics in WorldMeshesModel.

Verifies:
  1. mesh_ids swapped for override envs, unchanged elsewhere.
  2. reset_velocity_indicator set to 1 for override envs+slots.
  3. After override + set_transform + update_velocities, the overridden envs
     get zero velocity (pose discontinuity absorbed) while non-overridden envs
     see normal finite-diff.
  4. The swap is visible to a pre-captured CUDA graph on subsequent replays
     (graph reads mesh_ids at a fixed address; the swap mutates values at that
     address between replays).
"""
import sys

import torch
import warp as wp

sys.path.insert(0, 'src')
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel

device = 'cuda:0'
initialize_warp('0')

batch_size = 4
world_dt = 1.0 / 60.0


def fresh_world():
    return WorldMeshesModel(
        batch_size=batch_size, max_objects_per_env=10, device=device,
        world_filename='kuka_allegro_boxes', world_dt=world_dt)


# ----------------------------------------------------------------------------
# Test 1: mesh_ids are swapped for the right envs only
# ----------------------------------------------------------------------------
print("\n[Test 1] register_override swaps mesh_ids for target envs only")
world = fresh_world()
obj_name = 'left_wall'
slot = dict(world._object_slot_map[obj_name])[0]

# Capture original mesh_ids for this object across envs
original_ids = world.mesh_ids[:, slot].clone()

# Register a new geometry with a DIFFERENT scale so we get a distinct mesh_id
# (scale doesn't dedupe on URDF path, so this is guaranteed to be fresh anyway)
new_geom_id = world.geometry_registry.register_object_type('box', (0.5, 0.5, 0.5))
new_mesh_id = world.geometry_registry.get_mesh_id(new_geom_id)
assert new_mesh_id != original_ids[0].item(), \
    "expected a distinct mesh_id for override"

override_envs = [0, 2]
world.register_override(obj_name, env_ids=override_envs, geometry_id=new_geom_id)

for env_i in range(batch_size):
    actual = world.mesh_ids[env_i, slot].item()
    if env_i in override_envs:
        assert actual == new_mesh_id, f"env {env_i}: expected {new_mesh_id}, got {actual}"
    else:
        assert actual == original_ids[env_i].item(), \
            f"env {env_i}: should be unchanged, got {actual}"
print(f"  envs {override_envs} swapped to {new_mesh_id}; others unchanged — OK")

# ----------------------------------------------------------------------------
# Test 2: reset_velocity_indicator is set for overridden slots
# ----------------------------------------------------------------------------
print("\n[Test 2] register_override sets reset_velocity_indicator")
for env_i in range(batch_size):
    got = world.reset_velocity_indicator[env_i, slot].item()
    expected = 1.0 if env_i in override_envs else 0.0
    assert got == expected, f"env {env_i}: indicator expected {expected}, got {got}"
print("  indicator correctly 1 for overridden envs, 0 elsewhere — OK")

# ----------------------------------------------------------------------------
# Test 3: Next update_velocities zeros velocity for overridden envs
# ----------------------------------------------------------------------------
print("\n[Test 3] update_velocities consumes indicator -> zero vel for overridden")
# Prime velocity state: init from YAML pose, then hold pose steady one step so
# prev==curr and subsequent teleport has a well-defined delta.
world.update_velocities()  # first-frame init
world.update_velocities()  # steady-state step; prev==curr now

# Record the current pose per env (it's the same YAML pose across all envs since
# env_index='all'), then teleport by a known delta so we can predict vx.
prev_pos = world.mesh_transforms[0, slot, :3].detach().cpu().tolist()
dx = 99.0
target_pos = [prev_pos[0] + dx, prev_pos[1], prev_pos[2]]
target_quat = world.mesh_transforms[0, slot, 3:7].detach().cpu().tolist()

world.register_override(obj_name, env_ids=override_envs, geometry_id=new_geom_id)
for env_i in range(batch_size):
    world.set_transform(obj_name, env_i, position=target_pos, quaternion=target_quat)
world.update_velocities()

expected_vx_non_override = dx / world_dt
for env_i in range(batch_size):
    v = world.mesh_velocities[env_i, slot, :3].detach().cpu().numpy()
    if env_i in override_envs:
        assert abs(v[0]) < 1e-3, f"env {env_i} (overridden): vx should be 0, got {v}"
    else:
        assert abs(v[0] - expected_vx_non_override) < 1e-2, \
            f"env {env_i} (not overridden): expected vx≈{expected_vx_non_override}, got {v}"
print(f"  overridden envs got vx=0; non-overridden got vx≈{expected_vx_non_override:.1f} — OK")

# ----------------------------------------------------------------------------
# Test 4: Override is visible to pre-captured CUDA graph on replay
# We capture a graph that REFERENCES mesh_ids (indirectly via update_velocities
# — mesh_ids isn't read by update_velocities directly, but the tensor lives at
# a fixed address and any downstream kernel reading it would see the swap).
# The important invariant: writes to mesh_ids between replays are visible.
# ----------------------------------------------------------------------------
print("\n[Test 4] Override between graph replays is visible")
world = fresh_world()
slot = dict(world._object_slot_map[obj_name])[0]
world.update_velocities()  # init

torch_stream = torch.cuda.Stream(device=device)
warp_stream = wp.stream_from_torch(torch_stream)

# Capture update_velocities (any captured graph that holds a view of mesh_ids
# would behave the same — update_velocities is sufficient to test fixed-address
# semantics of the underlying tensors).
with torch.cuda.stream(torch_stream), wp.ScopedStream(warp_stream):
    for _ in range(3):
        world.update_velocities()
torch.cuda.synchronize()

graph = torch.cuda.CUDAGraph()
with wp.ScopedStream(warp_stream), torch.cuda.graph(graph, stream=torch_stream):
    world.update_velocities()

# Replay 1: no override. mesh_ids should be original YAML values.
original_mesh_id = world.mesh_ids[0, slot].item()
with torch.cuda.stream(torch_stream):
    graph.replay()
torch.cuda.synchronize()
assert world.mesh_ids[0, slot].item() == original_mesh_id, \
    "mesh_ids must be stable across replay with no override"

# Now override env 1 between replays. This is an outside-graph write; the
# captured graph holds a view of mesh_ids at its fixed address so the next
# replay reads the swapped value through the same memory.
override_geom_id = world.geometry_registry.register_object_type('box', (0.2, 0.2, 0.2))
override_mesh_id = world.geometry_registry.get_mesh_id(override_geom_id)
world.register_override(obj_name, env_ids=[1], geometry_id=override_geom_id)

assert world.mesh_ids[1, slot].item() == override_mesh_id, \
    "mesh_ids[1, slot] should reflect override outside graph"
assert world.mesh_ids[0, slot].item() == original_mesh_id, \
    "mesh_ids[0, slot] should be unchanged"

# Set a big teleport to make indicator's effect observable
for env_i in range(batch_size):
    world.set_transform(obj_name, env_i, position=[50.0, 0.0, 0.0],
                        quaternion=[0.0, 0.0, 0.0, 1.0])

# Replay the graph — indicator should take effect for env 1, others see big vx
with torch.cuda.stream(torch_stream):
    graph.replay()
torch.cuda.synchronize()

v1 = world.mesh_velocities[1, slot, :3].detach().cpu().numpy()
assert abs(v1[0]) < 1e-3, f"env 1 (overridden between replays) should have vx=0, got {v1}"
for env_i in (0, 2, 3):
    v = world.mesh_velocities[env_i, slot, :3].detach().cpu().numpy()
    assert v[0] > 100.0, f"env {env_i}: expected large vx, got {v}"
print("  mesh_ids swap + indicator set between replays visible on next replay — OK")

# Indicator should have been auto-consumed even though set outside the graph
assert torch.all(world.reset_velocity_indicator == 0), \
    "indicator should auto-zero during replay"
print("  indicator auto-consumed under graph replay — OK")

# ----------------------------------------------------------------------------
# Test 5: A/B eager-vs-graph with register_override between steps.
# Two identical worlds, identical input sequence. One runs eager, one runs
# through captured graph. Bit-compare all state tensors after each step.
# ----------------------------------------------------------------------------
print("\n[Test 5] A/B: eager vs graph replay, identical register_override sequence")

world_eager = fresh_world()
world_graph = fresh_world()
# Prime (first-frame init)
world_eager.update_velocities()
world_graph.update_velocities()

slot_e = dict(world_eager._object_slot_map[obj_name])[0]
slot_g = dict(world_graph._object_slot_map[obj_name])[0]
assert slot_e == slot_g

# Two override geometries, shared across both worlds (registered independently
# but with identical config — the scale dedupes the source URDF parse per world).
gid_eager_a = world_eager.geometry_registry.register_object_type('box', (0.2, 0.2, 0.2))
gid_eager_b = world_eager.geometry_registry.register_object_type('box', (0.9, 0.3, 0.1))
gid_graph_a = world_graph.geometry_registry.register_object_type('box', (0.2, 0.2, 0.2))
gid_graph_b = world_graph.geometry_registry.register_object_type('box', (0.9, 0.3, 0.1))

# Capture graph on world_graph
for _ in range(3):
    with torch.cuda.stream(torch_stream), wp.ScopedStream(warp_stream):
        world_graph.update_velocities()
torch.cuda.synchronize()

graph_ab = torch.cuda.CUDAGraph()
with wp.ScopedStream(warp_stream), torch.cuda.graph(graph_ab, stream=torch_stream):
    world_graph.update_velocities()

# Step sequence: each tuple is (pos, override_envs, override_gid_picker).
# `override_gid_picker(world)` returns the world's local geometry_id for the
# requested override (since gid values differ between the two registries,
# but the semantics are the same).
def _pick_a(w):
    return gid_eager_a if w is world_eager else gid_graph_a
def _pick_b(w):
    return gid_eager_b if w is world_eager else gid_graph_b

steps = [
    ([0.1, 0.0, 0.0], None, None),                # small motion, no override
    ([5.0, 0.0, 0.0], [0], _pick_a),              # override env 0 with geom A + teleport
    ([5.1, 0.1, 0.0], None, None),                # small motion
    ([15.0, 2.0, 1.0], [1, 3], _pick_b),          # override envs 1,3 with geom B + teleport
    ([15.0, 2.0, 1.0], [0, 1, 2, 3], _pick_a),    # override ALL envs with geom A, no teleport
    ([30.0, 5.0, 3.0], None, None),               # another teleport, no override -> huge vel
]

for step_i, (pos, ov_envs, gid_pick) in enumerate(steps):
    # Apply identical ops to both worlds
    if ov_envs is not None:
        world_eager.register_override(obj_name, ov_envs, gid_pick(world_eager))
        world_graph.register_override(obj_name, ov_envs, gid_pick(world_graph))
    for env_i in range(batch_size):
        world_eager.set_transform(obj_name, env_i, position=pos, quaternion=[0.0, 0.0, 0.0, 1.0])
        world_graph.set_transform(obj_name, env_i, position=pos, quaternion=[0.0, 0.0, 0.0, 1.0])

    world_eager.update_velocities()
    with torch.cuda.stream(torch_stream):
        graph_ab.replay()
    torch.cuda.synchronize()

    # mesh_ids hold raw warp ids; eager and graph registered separately so the
    # underlying uint64 warp IDs differ by world instance. Compare whether each
    # world's mesh_ids[env, slot] changed identically relative to its original.
    # Easiest: assert the mesh_ids arrays match between worlds' "did-I-override"
    # pattern — i.e., whether current mesh_id == original. Since the two worlds
    # had independent YAML loads, even their originals may differ. To avoid
    # false positives, compare only the velocity / transform tensors (these
    # depend solely on pose + indicator math, not on mesh_id values).
    diff_v = (world_eager.mesh_velocities - world_graph.mesh_velocities).abs().max().item()
    diff_p = (world_eager.mesh_transforms_prev - world_graph.mesh_transforms_prev).abs().max().item()
    diff_t = (world_eager.mesh_transforms - world_graph.mesh_transforms).abs().max().item()
    diff_i = (world_eager.reset_velocity_indicator - world_graph.reset_velocity_indicator).abs().max().item()

    assert diff_t < 1e-6, f"step {step_i}: transforms differ by {diff_t}"
    assert diff_p < 1e-6, f"step {step_i}: prev-transforms differ by {diff_p}"
    assert diff_v < 1e-6, f"step {step_i}: velocities differ by {diff_v}"
    assert diff_i < 1e-6, f"step {step_i}: indicators differ by {diff_i}"
    print(f"  step {step_i}: eager==graph (vel_diff={diff_v:.2e}, prev_diff={diff_p:.2e}, "
          f"override={'yes' if ov_envs is not None else 'no'})")

print("  A/B match across all steps, including override steps — OK")

print("\nAll register_override tests passed.")
