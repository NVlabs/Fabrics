#!/usr/bin/env python3
"""
Test collision-masking API on the bridge: named candidates, name-based toggle,
and propagation into world.mesh_indicator across refresh_nearest_k / named slots.

No Kit runtime required — synthetic pose tensors drive the bridge directly.

Verifies:
  1. register_candidate(..., name="foo") binds name → candidate_idx.
  2. Re-binding the same (name, idx) is a no-op; conflicts raise ValueError.
  3. set_candidate_collision_active by NAME propagates to mesh_indicator after
     refresh_nearest_k (indicator=0 for inactive, others stay at 1).
  4. Toggling back to active restores mesh_indicator=1 after next refresh.
  5. set_candidate_collision_active by int candidate_idx works the same.
  6. Unknown name → ValueError.
  7. CUDA-graph A/B: toggle outside graph, replay inside graph reflects the
     new state; matches eager bit-for-bit at 0.00e+00 diff.
  8. set_named_collision_active writes world.mesh_indicator directly for
     YAML / add_object slots; refresh_nearest_k doesn't overwrite those.
  9. Unknown name in set_named_collision_active → ValueError.
 10. register_candidate_from_usd wires geometry via the USD path, accepts
     name=, and sets collision-active just like register_candidate.
"""
import sys

import numpy as np
import torch
import warp as wp

sys.path.insert(0, 'src')
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel
from fabrics_sim.integration.isaac_lab import IsaacLabObjectBridge

device = 'cuda:0'
initialize_warp('0')

batch_size = 2
world_dt = 1.0 / 60.0


def unit_cube_mesh():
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


def fresh_bridge_and_world(num_candidates=3, num_dynamic_slots=2,
                           world_file=None, max_objects_per_env=6):
    world = WorldMeshesModel(
        batch_size=batch_size,
        max_objects_per_env=max_objects_per_env, device=device,
        world_filename=world_file, world_dt=world_dt,
        num_dynamic_slots=num_dynamic_slots)
    env_origins = torch.zeros(batch_size, 3, dtype=torch.float32, device=device)
    bridge = IsaacLabObjectBridge(
        world, env_origins, robot_height=0.0, device=device,
        num_candidates=num_candidates, hysteresis_radius=0.0)
    return world, bridge


def place_candidate(bridge, ci, xyz):
    """Set candidate pose in the robot-frame pool (all envs)."""
    for e in range(batch_size):
        bridge.candidate_transforms[e, ci, 0] = xyz[0]
        bridge.candidate_transforms[e, ci, 1] = xyz[1]
        bridge.candidate_transforms[e, ci, 2] = xyz[2]
        bridge.candidate_transforms[e, ci, 6] = 1.0  # identity quat.w (xyzw)


# ============================================================================
# Test 1: name binding on registration
# ============================================================================
print("\n[Test 1] register_candidate(..., name=...) binds name → idx")
_, bridge = fresh_bridge_and_world()
v, f = unit_cube_mesh()
bridge.register_candidate(0, v, f, name="cube_a")
bridge.register_candidate(1, v, f, name="cube_b")
assert bridge._candidate_name_to_idx == {"cube_a": 0, "cube_b": 1}
print(f"  bound: {bridge._candidate_name_to_idx} — OK")

# ============================================================================
# Test 2: re-binding semantics + conflicts
# ============================================================================
print("\n[Test 2] name/idx conflict detection")
# Idempotent rebind
bridge.register_candidate(0, v, f, name="cube_a")  # same pair → no-op
assert bridge._candidate_name_to_idx["cube_a"] == 0

# Name collision on a different idx
try:
    bridge.register_candidate(2, v, f, name="cube_a")
    assert False, "expected ValueError"
except ValueError as e:
    assert "cube_a" in str(e) and "already bound" in str(e)
print("  name→different-idx conflict raised — OK")

# idx already named, trying a second name
try:
    bridge.register_candidate(0, v, f, name="alias_for_a")
    assert False, "expected ValueError"
except ValueError as e:
    assert "already bound to name" in str(e)
print("  idx→second-name conflict raised — OK")

# ============================================================================
# Test 3: set_candidate_collision_active by NAME → mesh_indicator reflects
# ============================================================================
print("\n[Test 3] toggle off by name → mesh_indicator=0 after refresh")
world, bridge = fresh_bridge_and_world()
gid_a = bridge.register_candidate(0, v, f, name="cube_a")
gid_b = bridge.register_candidate(1, v, f, name="cube_b")
# Position so both are in top-K (num_dynamic_slots=2, num_candidates=3).
# Candidate 0 closest, 1 next, 2 (unregistered) has +1e10 mask.
place_candidate(bridge, 0, (0.10, 0.0, 0.0))
place_candidate(bridge, 1, (0.20, 0.0, 0.0))

bridge.refresh_nearest_k()
dyn_start = bridge._dyn_start
indicator_before = world.mesh_indicator[:, dyn_start:dyn_start + 2].detach().cpu().numpy()
assert (indicator_before == 1).all(), \
    f"expected all active before toggle, got {indicator_before}"

# Toggle cube_a off
bridge.set_candidate_collision_active("cube_a", active=False)
bridge.refresh_nearest_k()
# top_idx is sorted ascending, so slot_dyn_start holds candidate 0 (cube_a).
ind = world.mesh_indicator[:, dyn_start:dyn_start + 2].detach().cpu().numpy()
assert (ind[:, 0] == 0).all(), f"cube_a slot should be 0; got {ind[:, 0]}"
assert (ind[:, 1] == 1).all(), f"cube_b slot should be 1; got {ind[:, 1]}"
# mesh_id and transform still written (we still track the object, just skip collision).
assert (world.mesh_ids[:, dyn_start].detach().cpu().numpy()
        == world.geometry_registry.get_mesh_id(gid_a)).all()
print("  cube_a slot indicator=0, cube_b slot indicator=1, mesh_ids intact — OK")

# ============================================================================
# Test 4: toggle back on restores mesh_indicator=1
# ============================================================================
print("\n[Test 4] toggle on by name restores mesh_indicator")
bridge.set_candidate_collision_active("cube_a", active=True)
bridge.refresh_nearest_k()
ind2 = world.mesh_indicator[:, dyn_start:dyn_start + 2].detach().cpu().numpy()
assert (ind2 == 1).all(), f"all slots should be re-active; got {ind2}"
print("  all slots indicator=1 again — OK")

# ============================================================================
# Test 5: toggle by int candidate_idx (no name registered)
# ============================================================================
print("\n[Test 5] toggle by int candidate_idx")
world, bridge = fresh_bridge_and_world()
bridge.register_candidate(0, v, f)  # no name
bridge.register_candidate(1, v, f)
place_candidate(bridge, 0, (0.10, 0.0, 0.0))
place_candidate(bridge, 1, (0.20, 0.0, 0.0))
bridge.set_candidate_collision_active(0, env_ids=[0], active=False)  # only env 0
bridge.refresh_nearest_k()
ind = world.mesh_indicator[:, dyn_start].detach().cpu().numpy()
assert ind[0] == 0 and ind[1] == 1, f"expected [0, 1], got {ind.tolist()}"
print(f"  per-env toggle by int: env 0 off, env 1 on — OK")

# ============================================================================
# Test 6: unknown name → ValueError
# ============================================================================
print("\n[Test 6] unknown candidate name raises")
try:
    bridge.set_candidate_collision_active("never_registered")
    assert False, "expected ValueError"
except ValueError as e:
    assert "Unknown candidate name" in str(e)
print("  raised — OK")

# ============================================================================
# Test 7: CUDA-graph A/B — toggle outside, replay reflects new state
# ============================================================================
print("\n[Test 7] CUDA-graph replay reflects toggle changes")
world, bridge = fresh_bridge_and_world()
bridge.register_candidate(0, v, f, name="cube_a")
bridge.register_candidate(1, v, f, name="cube_b")
place_candidate(bridge, 0, (0.10, 0.0, 0.0))
place_candidate(bridge, 1, (0.20, 0.0, 0.0))
bridge.refresh_nearest_k()  # prime

torch_stream = torch.cuda.Stream(device=device)
warp_stream = wp.stream_from_torch(torch_stream)
with torch.cuda.stream(torch_stream), wp.ScopedStream(warp_stream):
    for _ in range(3):
        bridge.refresh_nearest_k()
torch.cuda.synchronize()

graph = torch.cuda.CUDAGraph()
with wp.ScopedStream(warp_stream), torch.cuda.graph(graph, stream=torch_stream):
    bridge.refresh_nearest_k()

# Toggle cube_a off BETWEEN captures — fancy-index write to a captured tensor.
bridge.set_candidate_collision_active("cube_a", active=False)

with torch.cuda.stream(torch_stream):
    graph.replay()
torch.cuda.synchronize()
ind_graph = world.mesh_indicator[:, dyn_start:dyn_start + 2].clone()

bridge.refresh_nearest_k()  # eager re-run on same state
ind_eager = world.mesh_indicator[:, dyn_start:dyn_start + 2].clone()

diff = (ind_graph - ind_eager).abs().max().item()
assert diff == 0, f"graph vs eager indicator diff = {diff}, expected 0"
assert (ind_graph[:, 0] == 0).all(), \
    f"graph replay: cube_a slot should be 0; got {ind_graph[:, 0]}"
print(f"  graph replay reflects toggle; diff vs eager = {diff} — OK")

# ============================================================================
# Test 8: set_named_collision_active writes YAML-slot mesh_indicator
# ============================================================================
print("\n[Test 8] set_named_collision_active on YAML-loaded slot")
# Use the kuka_allegro_boxes world which has named objects like 'left_wall'.
world, bridge = fresh_bridge_and_world(
    world_file='kuka_allegro_boxes', max_objects_per_env=12)
assert 'left_wall' in world._object_slot_map, \
    f"'left_wall' not in world slot map: {list(world._object_slot_map)}"
env_to_slot = dict(world._object_slot_map['left_wall'])
# Confirm initial indicator is 1 for those slots.
for e, s in env_to_slot.items():
    assert world.mesh_indicator[e, s] == 1, \
        f"expected YAML slot active; env {e} slot {s} indicator={world.mesh_indicator[e, s]}"

bridge.set_named_collision_active('left_wall', env_ids=[0], active=False)
# env 0 off, env 1 untouched
assert world.mesh_indicator[0, env_to_slot[0]] == 0
assert world.mesh_indicator[1, env_to_slot[1]] == 1
# refresh_nearest_k must NOT overwrite YAML-slot indicator (only dyn slots)
bridge.refresh_nearest_k()
assert world.mesh_indicator[0, env_to_slot[0]] == 0, \
    "refresh_nearest_k clobbered YAML-slot indicator"
print(f"  left_wall disabled in env 0; refresh_nearest_k preserved the write — OK")

# Toggle back on
bridge.set_named_collision_active('left_wall', env_ids=[0], active=True)
assert world.mesh_indicator[0, env_to_slot[0]] == 1

# ============================================================================
# Test 9: unknown object name in set_named_collision_active → ValueError
# ============================================================================
print("\n[Test 9] unknown YAML name raises")
try:
    bridge.set_named_collision_active('does_not_exist', env_ids=[0], active=False)
    assert False, "expected ValueError"
except ValueError as e:
    assert "Unknown named object" in str(e)
print("  raised — OK")

# ============================================================================
# Test 10: register_candidate_from_usd with name
# ============================================================================
print("\n[Test 10] register_candidate_from_usd respects name + active-mask flow")


class _Attr:
    def __init__(self, val): self._v = val
    def Get(self): return self._v


class MockMeshPrim:
    """Duck-type enough of UsdGeom.Mesh for extract_collision_mesh."""
    def __init__(self, pts, idx, cnt, path="/World/AssetX"):
        self._p = _Attr(pts); self._i = _Attr(idx); self._c = _Attr(cnt); self._path = path

    def GetPointsAttr(self): return self._p
    def GetFaceVertexIndicesAttr(self): return self._i
    def GetFaceVertexCountsAttr(self): return self._c
    def GetPath(self): return self._path


v_list = [tuple(x) for x in v.tolist()]
idx_list = f.flatten().tolist()
cnt_list = [3] * f.shape[0]
mesh_prim = MockMeshPrim(v_list, idx_list, cnt_list)

world, bridge = fresh_bridge_and_world()
bridge.register_candidate_from_usd(
    0, mesh_prim, usd_path="/assets/cube.usd", name="usd_cube")
assert bridge._candidate_name_to_idx == {"usd_cube": 0}
place_candidate(bridge, 0, (0.1, 0.0, 0.0))
bridge.refresh_nearest_k()
assert (world.mesh_indicator[:, dyn_start] == 1).all()

bridge.set_candidate_collision_active("usd_cube", active=False)
bridge.refresh_nearest_k()
assert (world.mesh_indicator[:, dyn_start] == 0).all()
print("  USD-registered candidate toggled off via name → indicator=0 — OK")

print("\nAll collision-masking tests passed.")
