#!/usr/bin/env python3
"""
Test GeometryRegistry.register_from_usd with a mock USD API.

No pxr or Kit runtime required — we duck-type the minimal mesh interface
(``GetPointsAttr().Get()``, ``GetPath()``, etc.) that the USD code path reads.

Verifies:
  1. register_from_usd produces warp mesh points/indices bit-identical to
     registering the same mesh via extract_collision_mesh + register_from_trimesh.
  2. Scale baking matches: mesh points = vertices * scale (per-axis).
  3. Equivalence also holds with non-trivial scale: USD path with scale=s
     equals trimesh path with vertices pre-multiplied by s.
  4. Dedup: same (usd_path, scale) returns same id; different scale or
     different usd_path allocates a fresh id.
  5. dedupe=False forces a fresh id even on an identical call.
  6. usd_path defaults to str(mesh_prim.GetPath()) when not supplied.
  7. Non-triangle face error from extract_collision_mesh propagates up.
"""
import sys

import numpy as np

sys.path.insert(0, 'src')
from fabrics_sim.integration.usd_utils import extract_collision_mesh
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.geometry_registry import GeometryRegistry


class _Attr:
    def __init__(self, value):
        self._v = value

    def Get(self):
        return self._v


class MockMesh:
    """Minimal UsdGeom.Mesh duck type for testing.

    Exposes GetPath() alongside the attribute accessors so the USD code
    path can extract a default dedup key.
    """

    def __init__(self, points, indices, counts, path="/World/MockAsset"):
        self._p = _Attr(points)
        self._i = _Attr(indices)
        self._c = _Attr(counts)
        self._path = path

    def GetPointsAttr(self):
        return self._p

    def GetFaceVertexIndicesAttr(self):
        return self._i

    def GetFaceVertexCountsAttr(self):
        return self._c

    def GetPath(self):
        return self._path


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


def _mesh_points(warp_mesh):
    """Copy warp mesh points to a numpy (N, 3) float32 array."""
    return warp_mesh.points.numpy().astype(np.float32).reshape(-1, 3)


def _mesh_indices(warp_mesh):
    """Copy warp mesh indices to a flat numpy int32 array."""
    return warp_mesh.indices.numpy().astype(np.int32).reshape(-1)


initialize_warp('0')
device = 'cuda:0'

# ----------------------------------------------------------------------------
# Test 1: USD path equals trimesh path (no scale)
# ----------------------------------------------------------------------------
print("\n[Test 1] register_from_usd equals extract+register_from_trimesh")
points, indices, counts = unit_cube_data()
mesh_mock = MockMesh(points, indices, counts, path="/World/Cube_1")

reg = GeometryRegistry(device=device)
gid_usd = reg.register_from_usd(mesh_mock)
mesh_usd = reg.get_mesh(gid_usd)

v, f = extract_collision_mesh(mesh_mock)
gid_tm = reg.register_from_trimesh(v, f, dedupe=False)
mesh_tm = reg.get_mesh(gid_tm)

np.testing.assert_array_equal(_mesh_points(mesh_usd), _mesh_points(mesh_tm))
np.testing.assert_array_equal(_mesh_indices(mesh_usd), _mesh_indices(mesh_tm))
assert reg.get_scale(gid_usd) == (1.0, 1.0, 1.0)
print(f"  points and indices bit-identical across both paths — OK")

# ----------------------------------------------------------------------------
# Test 2: scale baking — mesh points = vertices * scale
# ----------------------------------------------------------------------------
print("\n[Test 2] scale baked into USD mesh points")
scale = (2.0, 3.0, 4.0)
mesh_mock2 = MockMesh(points, indices, counts, path="/World/Cube_scaled")
reg2 = GeometryRegistry(device=device)
gid_scaled = reg2.register_from_usd(mesh_mock2, scale=scale)
baked_points = _mesh_points(reg2.get_mesh(gid_scaled))

expected = np.asarray(points, dtype=np.float32) * np.asarray(scale, dtype=np.float32)
np.testing.assert_array_equal(baked_points, expected)
assert reg2.get_scale(gid_scaled) == scale
print(f"  scale {scale} baked into points — OK")

# ----------------------------------------------------------------------------
# Test 3: equivalence holds with scale — USD(scale=s) == trimesh(v*s)
# ----------------------------------------------------------------------------
print("\n[Test 3] USD(scale=s) equals trimesh with pre-scaled vertices")
gid_usd_s = reg2.register_from_usd(
    MockMesh(points, indices, counts, path="/World/scalecheck_usd"), scale=scale)
v_pre_scaled = np.asarray(points, dtype=np.float32) * np.asarray(scale, dtype=np.float32)
gid_tm_s = reg2.register_from_trimesh(v_pre_scaled, np.asarray(indices).reshape(-1, 3),
                                      dedupe=False)
np.testing.assert_array_equal(
    _mesh_points(reg2.get_mesh(gid_usd_s)),
    _mesh_points(reg2.get_mesh(gid_tm_s)))
np.testing.assert_array_equal(
    _mesh_indices(reg2.get_mesh(gid_usd_s)),
    _mesh_indices(reg2.get_mesh(gid_tm_s)))
print("  equivalence preserved under scale — OK")

# ----------------------------------------------------------------------------
# Test 4: dedup on (usd_path, scale)
# ----------------------------------------------------------------------------
print("\n[Test 4] (usd_path, scale) dedup behavior")
reg3 = GeometryRegistry(device=device)
m = MockMesh(points, indices, counts, path="/World/Cube_A")
# Two calls with same path + scale — dedup should collapse them.
gid_a1 = reg3.register_from_usd(m, scale=(1.0, 1.0, 1.0), usd_path="/assets/cube.usd")
gid_a2 = reg3.register_from_usd(m, scale=(1.0, 1.0, 1.0), usd_path="/assets/cube.usd")
# Same path, different scale → fresh id.
gid_a3 = reg3.register_from_usd(m, scale=(2.0, 2.0, 2.0), usd_path="/assets/cube.usd")
# Different path, same scale → fresh id.
gid_a4 = reg3.register_from_usd(m, scale=(1.0, 1.0, 1.0), usd_path="/assets/other.usd")

assert gid_a1 == gid_a2, f"identical (path, scale) should dedup: {gid_a1} vs {gid_a2}"
assert gid_a1 != gid_a3, f"different scale must get fresh id: {gid_a1} vs {gid_a3}"
assert gid_a1 != gid_a4, f"different path must get fresh id: {gid_a1} vs {gid_a4}"
# Deduped ids point to the same BVH.
assert reg3.get_mesh_id(gid_a1) == reg3.get_mesh_id(gid_a2)
assert reg3.get_mesh_id(gid_a1) != reg3.get_mesh_id(gid_a3)
print(f"  (path, scale) dedup: shared {gid_a1}, scaled {gid_a3}, other-path {gid_a4} — OK")

# ----------------------------------------------------------------------------
# Test 5: dedupe=False forces a fresh id
# ----------------------------------------------------------------------------
print("\n[Test 5] dedupe=False forces fresh id")
gid_a5 = reg3.register_from_usd(m, scale=(1.0, 1.0, 1.0),
                                usd_path="/assets/cube.usd", dedupe=False)
assert gid_a5 != gid_a1, f"dedupe=False must allocate fresh: {gid_a5} == {gid_a1}"
assert reg3.get_mesh_id(gid_a5) != reg3.get_mesh_id(gid_a1), \
    "dedupe=False must produce a distinct warp mesh_id"
print(f"  fresh id {gid_a5} allocated — OK")

# ----------------------------------------------------------------------------
# Test 6: usd_path defaults to prim.GetPath()
# ----------------------------------------------------------------------------
print("\n[Test 6] usd_path default fallback to prim.GetPath()")
reg4 = GeometryRegistry(device=device)
m6a = MockMesh(points, indices, counts, path="/World/auto_A")
m6b = MockMesh(points, indices, counts, path="/World/auto_B")
m6a_dup = MockMesh(points, indices, counts, path="/World/auto_A")

gid_6a = reg4.register_from_usd(m6a)
gid_6b = reg4.register_from_usd(m6b)
gid_6a_dup = reg4.register_from_usd(m6a_dup)  # same path as m6a → dedup

assert gid_6a != gid_6b, "different GetPath should not dedup"
assert gid_6a == gid_6a_dup, "same GetPath should dedup"
print(f"  GetPath-based dedup: A={gid_6a}, B={gid_6b}, A_dup={gid_6a_dup} — OK")

# ----------------------------------------------------------------------------
# Test 7: non-triangle face error propagates
# ----------------------------------------------------------------------------
print("\n[Test 7] non-triangle face raises via register_from_usd")
bad_counts = [3, 3, 4, 3]
bad_indices = [0, 1, 2, 0, 2, 3, 0, 1, 2, 3, 0, 2, 3]
bad_points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
bad_mesh = MockMesh(bad_points, bad_indices, bad_counts, path="/World/bad")
try:
    reg4.register_from_usd(bad_mesh)
    assert False, "expected ValueError for non-triangle face"
except ValueError as e:
    assert "non-triangle" in str(e), f"unexpected error message: {e}"
print(f"  ValueError propagated — OK")

print("\nAll register_from_usd tests passed.")
