#!/usr/bin/env python3
"""
Test USD collision-mesh extraction with a mock USD API.

No pxr or Kit runtime required — we duck-type the minimal mesh interface
(``GetPointsAttr().Get()``, etc.) that ``extract_collision_mesh`` reads.
Verifies:
  1. Happy path: triangle mesh with matching points/indices/counts → correct arrays.
  2. Non-triangle faces raise ValueError with a descriptive message.
  3. Empty points raise ValueError.
  4. Missing indices raise ValueError.
  5. End-to-end: extracted (vertices, faces) register cleanly into a
     GeometryRegistry and the resulting warp mesh has the expected point count.
"""
import sys

import numpy as np
import pytest

sys.path.insert(0, 'src')
from fabrics_sim.integration.usd_utils import extract_collision_mesh


class _Attr:
    def __init__(self, value):
        self._v = value

    def Get(self):
        return self._v


class MockMesh:
    """Minimal UsdGeom.Mesh duck type for testing."""

    def __init__(self, points, indices, counts):
        self._p = _Attr(points)
        self._i = _Attr(indices)
        self._c = _Attr(counts)

    def GetPointsAttr(self):
        return self._p

    def GetFaceVertexIndicesAttr(self):
        return self._i

    def GetFaceVertexCountsAttr(self):
        return self._c


def unit_cube_data():
    points = [
        (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
        (-0.5, -0.5,  0.5), (0.5, -0.5,  0.5), (0.5, 0.5,  0.5), (-0.5, 0.5,  0.5),
    ]
    indices = [
        0, 2, 1, 0, 3, 2,
        4, 5, 6, 4, 6, 7,
        0, 1, 5, 0, 5, 4,
        2, 3, 7, 2, 7, 6,
        1, 2, 6, 1, 6, 5,
        0, 4, 7, 0, 7, 3,
    ]
    counts = [3] * 12
    return points, indices, counts


# ----------------------------------------------------------------------------
# Test 1: happy path
# ----------------------------------------------------------------------------
print("\n[Test 1] extract_collision_mesh: unit cube")
points, indices, counts = unit_cube_data()
mesh = MockMesh(points, indices, counts)
v, f = extract_collision_mesh(mesh)
assert v.shape == (8, 3), f"expected (8, 3), got {v.shape}"
assert v.dtype == np.float32
assert f.shape == (12, 3), f"expected (12, 3), got {f.shape}"
assert f.dtype == np.int32
assert np.allclose(v[0], [-0.5, -0.5, -0.5])
assert f[0, 0] == 0 and f[0, 1] == 2 and f[0, 2] == 1
print("  8 verts, 12 triangles, dtypes + values correct — OK")

# ----------------------------------------------------------------------------
# Test 2: non-triangle faces raise
# ----------------------------------------------------------------------------
print("\n[Test 2] quad face raises ValueError")
bad_counts = [3, 3, 4, 3]  # one quad
bad_indices = [0, 1, 2, 0, 2, 3, 0, 1, 2, 3, 0, 2, 3]
bad_points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
try:
    extract_collision_mesh(MockMesh(bad_points, bad_indices, bad_counts))
    assert False, "expected ValueError for non-triangle face"
except ValueError as e:
    assert "non-triangle" in str(e), f"unexpected error message: {e}"
print(f"  raised as expected — OK")

# ----------------------------------------------------------------------------
# Test 3: empty points raise
# ----------------------------------------------------------------------------
print("\n[Test 3] empty points raises ValueError")
try:
    extract_collision_mesh(MockMesh([], [], []))
    assert False, "expected ValueError for empty points"
except ValueError as e:
    assert "no points" in str(e)
print("  raised as expected — OK")

# ----------------------------------------------------------------------------
# Test 4: None indices raise
# ----------------------------------------------------------------------------
print("\n[Test 4] None indices raise ValueError")
try:
    extract_collision_mesh(MockMesh([(0, 0, 0)], None, [3]))
    assert False, "expected ValueError for None indices"
except ValueError as e:
    assert "no face vertex indices" in str(e)
print("  raised as expected — OK")

# ----------------------------------------------------------------------------
# Test 5: extracted data registers into GeometryRegistry + produces valid mesh
# ----------------------------------------------------------------------------
print("\n[Test 5] End-to-end: extract -> register -> warp mesh")
import warp as wp
import torch
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.geometry_registry import GeometryRegistry

initialize_warp('0')
device = 'cuda:0'

points, indices, counts = unit_cube_data()
mesh = MockMesh(points, indices, counts)
v, f = extract_collision_mesh(mesh)

reg = GeometryRegistry(device=device)
gid = reg.register_from_trimesh(v, f)
warp_mesh = reg.get_mesh(gid)
mesh_id = reg.get_mesh_id(gid)

# warp mesh has 8 points (same as vertex count) and has a valid mesh_id
assert warp_mesh.points.shape[0] == 8, f"expected 8 points, got {warp_mesh.points.shape[0]}"
assert mesh_id != 0
# Face count: total indices / 3 = 12
# warp.Mesh.indices should be 36 (12 faces * 3 indices each)
assert warp_mesh.indices.shape[0] == 36
print("  8 verts + 12 triangles -> warp mesh with 36 flat indices — OK")

# ----------------------------------------------------------------------------
# Test 6: GeometryRegistry dedup — repeated trimesh registrations share one BVH
# ----------------------------------------------------------------------------
print("\n[Test 6] register_from_trimesh dedup")
reg2 = GeometryRegistry(device=device)
v_a = np.array(points, dtype=np.float32)
f_a = np.array(indices, dtype=np.int32).reshape(-1, 3)
gid1 = reg2.register_from_trimesh(v_a, f_a)
gid2 = reg2.register_from_trimesh(v_a, f_a)  # identical bytes
gid3 = reg2.register_from_trimesh(v_a + 0.1, f_a)  # perturbed -> different
gid4 = reg2.register_from_trimesh(v_a, f_a, dedupe=False)  # force fresh

assert gid1 == gid2, f"identical mesh should dedup: {gid1} vs {gid2}"
assert gid1 != gid3, f"perturbed mesh must get fresh id: {gid1} vs {gid3}"
assert gid1 != gid4, f"dedupe=False must allocate fresh: {gid1} vs {gid4}"
assert reg2.get_mesh_id(gid1) == reg2.get_mesh_id(gid2), \
    "deduped ids must map to the same warp mesh_id"
assert reg2.get_mesh_id(gid1) != reg2.get_mesh_id(gid4), \
    "dedupe=False must produce a distinct warp mesh_id"
print(f"  identical bytes -> gid {gid1} (reused); perturbed -> {gid3}; "
      f"dedupe=False -> {gid4} — OK")

# ----------------------------------------------------------------------------
# Test 7: Deduped geometry works through a captured CUDA graph
# ----------------------------------------------------------------------------
print("\n[Test 7] Deduped geometry survives CUDA graph replay")
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel
from fabrics_sim.integration.isaac_lab import IsaacLabObjectBridge

batch_size = 4
world_dt = 1.0 / 60.0
world = WorldMeshesModel(
    batch_size=batch_size, max_objects_per_env=6, device=device,
    world_filename=None, world_dt=world_dt, num_dynamic_slots=3)
env_origins = torch.zeros(batch_size, 3, dtype=torch.float32, device=device)
bridge = IsaacLabObjectBridge(
    world, env_origins, robot_height=0.0, device=device,
    num_candidates=3, hysteresis_radius=0.0)

# Register 3 candidates with identical geometry — dedup should collapse to one BVH
gids = [bridge.register_candidate(c, v_a, f_a) for c in range(3)]
assert len(set(gids)) == 1, \
    f"identical-mesh candidates should share one geometry_id: {gids}"
print(f"  3 candidates all share geometry_id {gids[0]} (dedup hit)")

# But each candidate slot in the pool gets the same mesh_id, which is correct
# because the BVH is shared but per-candidate transforms differ.
shared_mesh_id = world.geometry_registry.get_mesh_id(gids[0])
for c in range(3):
    got = bridge.candidate_mesh_ids[0, c].item()
    assert got == shared_mesh_id, f"candidate {c} mesh_id wrong: {got}"
print(f"  all 3 candidate pool slots point to shared warp mesh_id {shared_mesh_id}")

# Put candidates at distinct positions so top-K picks different candidates.
for c in range(3):
    bridge.candidate_transforms[:, c, 0] = float(c + 1) * 0.4
    bridge.candidate_transforms[:, c, 1] = 0.0
    bridge.candidate_transforms[:, c, 2] = 0.5
    bridge.candidate_transforms[:, c, 6] = 1.0

# Prime + capture refresh_nearest_k + update_velocities
bridge.refresh_nearest_k()
world.update_velocities()

torch_stream = torch.cuda.Stream(device=device)
warp_stream = wp.stream_from_torch(torch_stream)
with torch.cuda.stream(torch_stream), wp.ScopedStream(warp_stream):
    for _ in range(3):
        bridge.refresh_nearest_k()
        world.update_velocities()
torch.cuda.synchronize()

graph = torch.cuda.CUDAGraph()
with wp.ScopedStream(warp_stream), torch.cuda.graph(graph, stream=torch_stream):
    bridge.refresh_nearest_k()
    world.update_velocities()

# Replay with rearranged positions — topk should pick the closest K, all using
# the shared BVH. No shape changes, no graph issues.
bridge.candidate_transforms[:, 0, 0] = 3.0  # push cand 0 far
bridge.candidate_transforms[:, 1, 0] = 0.2  # pull cand 1 close
with torch.cuda.stream(torch_stream):
    graph.replay()
torch.cuda.synchronize()

# Every active dynamic slot should hold the shared mesh_id
dyn_ids = world.mesh_ids[:, bridge._dyn_start:bridge._dyn_end]
assert (dyn_ids == shared_mesh_id).all(), \
    f"dynamic slots don't all have shared mesh_id: {dyn_ids.tolist()}"
print("  graph replay after dedup: all active slots hold shared mesh_id — OK")

print("\nAll USD util tests passed.")
