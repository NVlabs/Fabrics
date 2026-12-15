"""USD collision-mesh extraction helpers for the Isaac Lab bridge.

Callers typically have a USD prim tree for each object (/World/envs/env_N/object/...)
and need to find the *collision* geometry (simplified mesh used for physics) to
register with the fabric's collision layer. Visual meshes are orders of magnitude
more detailed and often include internal geometry that would produce false
collisions — they must not be used.

``pxr`` is imported lazily so this module can be imported anywhere
fabrics-sim runs; the actual extraction functions require the USD Python
bindings from Isaac Lab's Kit environment or a standalone USD build.

Typical use:

    from fabrics_sim.integration.usd_utils import find_collision_mesh_prim, extract_collision_mesh

    prim = find_collision_mesh_prim(stage.GetPrimAtPath("/World/envs/env_0/object"))
    vertices, faces = extract_collision_mesh(prim)
    bridge.register_candidate(0, vertices, faces, env_ids=[0])
"""

import numpy as np


def extract_collision_mesh(mesh):
    """Extract (vertices, faces) from a USD Mesh.

    ``mesh`` may be either a ``UsdGeom.Mesh`` schema object (preferred) or any
    duck-typed equivalent that exposes ``GetPointsAttr()``,
    ``GetFaceVertexIndicesAttr()``, and ``GetFaceVertexCountsAttr()`` methods
    returning attributes whose ``.Get()`` yields array-like values. The latter
    makes this function testable without the ``pxr`` bindings installed.

    :param mesh: UsdGeom.Mesh-compatible object.
    :return: ``(vertices, faces)`` as numpy arrays — ``vertices`` is ``(N, 3)``
        float32, ``faces`` is ``(M, 3)`` int32.
    :raises ValueError: if the mesh has no points, no indices, or non-triangle
        faces. Callers must triangulate upstream; we refuse to silently
        triangulate because the choice of diagonal affects collision behavior
        and should be explicit.
    """
    # If input is a raw Usd.Prim, wrap it as UsdGeom.Mesh to expose the schema
    # accessors. Duck-typed test mocks already have GetPointsAttr directly, so
    # only wrap when the attribute is missing.
    if not hasattr(mesh, "GetPointsAttr"):
        from pxr import UsdGeom
        mesh = UsdGeom.Mesh(mesh)
        if not mesh:
            raise ValueError("Input prim is not a UsdGeom.Mesh.")

    points_attr = mesh.GetPointsAttr().Get()
    if points_attr is None or len(points_attr) == 0:
        raise ValueError("Mesh has no points.")
    vertices = np.asarray(points_attr, dtype=np.float32)

    indices_attr = mesh.GetFaceVertexIndicesAttr().Get()
    if indices_attr is None:
        raise ValueError("Mesh has no face vertex indices.")
    indices = np.asarray(indices_attr, dtype=np.int32)

    counts_attr = mesh.GetFaceVertexCountsAttr().Get()
    counts = np.asarray(counts_attr, dtype=np.int32)
    nontri = counts[counts != 3]
    if nontri.size > 0:
        raise ValueError(
            f"Mesh contains {nontri.size} non-triangle faces "
            f"(counts: {np.unique(counts).tolist()}). Triangulate the mesh "
            "upstream before calling extract_collision_mesh.")

    faces = indices.reshape(-1, 3)
    return vertices, faces


def find_collision_mesh_prim(root_prim,
                             collision_hints=("collisions", "collision")):
    """Walk a USD prim subtree and return the first collision-mesh prim.

    Search strategy, in order:
        1. If ``root_prim`` is itself a ``UsdGeom.Mesh`` with a
           ``PhysicsCollisionAPI`` applied, return it.
        2. Look for descendant prims whose name matches one of ``collision_hints``
           (case-insensitive); return the first ``UsdGeom.Mesh`` found in that
           subtree.
        3. Fall back to any ``UsdGeom.Mesh`` in the subtree that has
           ``PhysicsCollisionAPI`` applied.
        4. Raise ``ValueError`` with a descriptive message.

    :param root_prim: a USD prim to start searching from.
    :param collision_hints: tuple of directory/prim name substrings treated as
        "here's the collision geometry" markers. Default covers common
        conventions.
    :return: the first matching ``UsdGeom.Mesh`` prim.
    """
    try:
        from pxr import UsdGeom, UsdPhysics  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "find_collision_mesh_prim requires the pxr USD bindings. "
            "Use Isaac Lab's Kit environment or install USD stand-alone. "
            "Original error: " + str(exc))
    from pxr import UsdGeom, UsdPhysics

    def _is_mesh(p):
        return p.IsA(UsdGeom.Mesh)

    def _has_collision_api(p):
        return p.HasAPI(UsdPhysics.CollisionAPI)

    # (1) root itself is a collision mesh
    if _is_mesh(root_prim) and _has_collision_api(root_prim):
        return root_prim

    hints_lower = tuple(h.lower() for h in collision_hints)

    # (2) descendants whose name matches a hint — take the first mesh underneath
    for desc in root_prim.GetAllChildren():
        if any(h in desc.GetName().lower() for h in hints_lower):
            # Look for a mesh under this hinted prim (DFS)
            stack = [desc]
            while stack:
                p = stack.pop()
                if _is_mesh(p):
                    return p
                stack.extend(p.GetAllChildren())

    # (3) fallback: any mesh with PhysicsCollisionAPI
    stack = [root_prim]
    while stack:
        p = stack.pop()
        if _is_mesh(p) and _has_collision_api(p):
            return p
        stack.extend(p.GetAllChildren())

    raise ValueError(
        f"No collision mesh found under {root_prim.GetPath()}. "
        f"Checked: self-is-mesh-with-CollisionAPI, descendants named "
        f"{list(collision_hints)}, any mesh with PhysicsCollisionAPI.")
