"""Registry for unique collision geometries (mesh + BVH) keyed by source and scale.

The registry owns warp.Mesh instances. Callers register a geometry via one of the
``register_from_*`` entry points and receive an opaque integer ``geometry_id``.
Identical registrations (same source, same scale) dedupe to the same id, so
multiple named world objects that share geometry share a single BVH.

Scale is baked into the mesh points at registration time; the collision kernel
only ever sees rigid 7-float transforms.
"""

import numpy as np
import warp as wp

from fabrics_sim.utils.path_utils import get_object_mesh_path
from fabrics_sim.utils.warp_compat import Mesh


@wp.kernel
def _scale_mesh_points(
    source_points: wp.array(dtype=wp.vec3),
    scaling: wp.vec3,
    scaled_points: wp.array(dtype=wp.vec3),
):
    """Apply per-axis scaling to mesh points (no rigid transform)."""
    tid = wp.tid()
    scaled_points[tid] = cw_mul(scaling, source_points[tid])


class GeometryRegistry:
    """Dedupe-aware store of unique warp meshes (BVHs) for world collision objects.

    The dedup key is ``(source_type, identifier, scale_tuple)``. Re-registering
    with the same key returns the existing ``geometry_id``; a different scale or
    identifier allocates a new entry.
    """

    def __init__(self, device):
        self._device = device
        self._entries = {}
        self._source_meshes = {}
        self._next_id = 0
        # Dedup table for trimesh registrations keyed by content hash.
        # Registry insertions happen outside any CUDA graph (scene setup),
        # but the returned geometry_id -> mesh_id mapping the bridge writes
        # into fabric tensors is stable, so graph replay is unaffected.
        self._trimesh_key_to_id = {}
        # Dedup table for USD registrations keyed by (usd_path, scale). Callers
        # pass a shared asset identifier (e.g. the source .usd file path) to
        # collapse many instances of the same asset onto a single BVH.
        self._usd_key_to_id = {}

    def register_object_type(self, type_name: str, scale: tuple[float, float, float]) -> int:
        """Register a scaled collision mesh from the object mesh manifest.

        Each call returns a fresh ``geometry_id`` with its own baked BVH, even
        if an earlier call used an identical (type, scale). YAML worlds
        are typically small and callers may rely on each named object owning
        a distinct mesh instance. The unscaled source mesh is still cached so
        mesh loading happens only once per type. USD-sourced geometries dedup
        on ``(usd_path, scale)`` instead — see :meth:`register_from_usd`.

        :param type_name: str, world object type listed in the bound fabrics_objects meshes.yaml
        :param scale: 3-tuple of floats (sx, sy, sz)
        :return: ``geometry_id`` (int), opaque handle into this registry
        """
        scale_key = tuple(float(x) for x in scale)

        if type_name not in self._source_meshes:
            self._source_meshes[type_name] = self._load_source_mesh(type_name)
        source_mesh = self._source_meshes[type_name]

        scaled_mesh = self._bake_scaled_mesh(source_mesh, scale_key)

        geometry_id = self._next_id
        self._next_id += 1
        self._entries[geometry_id] = {
            "mesh": scaled_mesh,
            "scale": scale_key,
            "source_type": "mesh",
            "identifier": type_name,
        }
        return geometry_id

    def register_from_trimesh(self, vertices, faces, dedupe=True):
        """Register a geometry from raw vertex / face arrays.

        By default, dedupes by content hash — repeated registrations of the
        same mesh (common when many envs share identical Isaac Lab objects)
        return the same ``geometry_id`` so BVH count scales with *unique*
        geometries, not instances. Pass ``dedupe=False`` to force a fresh
        entry per call.

        :param vertices: (N, 3) array-like of float point coordinates
        :param faces: (M, 3) array-like of int vertex indices
        :param dedupe: if True (default), content-hash dedup; if False, fresh id.
        :return: ``geometry_id`` (int)
        """
        if hasattr(vertices, 'detach'):
            v_np = vertices.detach().cpu().numpy().astype(np.float32)
        else:
            v_np = np.asarray(vertices, dtype=np.float32)
        if hasattr(faces, 'detach'):
            f_np = faces.detach().cpu().numpy().astype(np.int32)
        else:
            f_np = np.asarray(faces, dtype=np.int32)
        # Ensure C-contiguous so tobytes() is deterministic regardless of strides
        v_np = np.ascontiguousarray(v_np)
        f_np = np.ascontiguousarray(f_np)

        if dedupe:
            # Combine shape + content into the key so a different shape never
            # collides with identical-bytes-but-different-layout data.
            key = (v_np.shape, f_np.shape, v_np.tobytes(), f_np.tobytes())
            existing = self._trimesh_key_to_id.get(key)
            if existing is not None:
                return existing

        mesh_wrapper = Mesh(v_np.flatten().tolist(), f_np.flatten().tolist())
        mesh_wrapper.finalize(device=self._device)
        mesh = mesh_wrapper.mesh
        mesh.refit()

        geometry_id = self._next_id
        self._next_id += 1
        self._entries[geometry_id] = {
            "mesh": mesh,
            "scale": (1.0, 1.0, 1.0),
            "source_type": "trimesh",
            "identifier": None,
        }
        if dedupe:
            self._trimesh_key_to_id[key] = geometry_id
        return geometry_id

    def register_from_usd(self, mesh_prim, scale=(1.0, 1.0, 1.0),
                          usd_path=None, dedupe=True):
        """Register collision geometry from a USD mesh prim.

        Internally calls :func:`~fabrics_sim.integration.usd_utils.extract_collision_mesh`
        to pull ``(vertices, faces)`` out of the prim, then bakes ``scale`` into
        the vertex array and finalizes a warp mesh. The ``(usd_path, scale)``
        pair is the dedup key: callers that want many scene-graph instances of
        the same referenced asset to share a single BVH should pass a stable
        ``usd_path`` identifier (e.g. the asset's source USD file path or any
        string they guarantee is shared across instances of that asset).

        If ``usd_path`` is ``None``, it falls back to ``str(mesh_prim.GetPath())``
        — convenient for ad-hoc use, but won't dedup across prim-graph instances
        since every instance has a distinct scene-graph path.

        :param mesh_prim: ``UsdGeom.Mesh`` or raw ``Usd.Prim`` — anything
            :func:`extract_collision_mesh` accepts.
        :param scale: 3-tuple of floats, per-axis scale baked into mesh points.
        :param usd_path: string identifying the asset for dedup. Defaults to
            the prim's scene-graph path.
        :param dedupe: if True (default), dedup on ``(usd_path, scale)``.
        :return: ``geometry_id`` (int).
        """
        from fabrics_sim.integration.usd_utils import extract_collision_mesh

        scale_key = tuple(float(x) for x in scale)
        if usd_path is None:
            usd_path = str(mesh_prim.GetPath())
        key = (str(usd_path), scale_key)

        if dedupe:
            existing = self._usd_key_to_id.get(key)
            if existing is not None:
                return existing

        vertices, faces = extract_collision_mesh(mesh_prim)

        scale_arr = np.asarray(scale_key, dtype=np.float32)
        scaled_verts = np.ascontiguousarray(
            vertices.astype(np.float32) * scale_arr)
        f_np = np.ascontiguousarray(faces.astype(np.int32))

        mesh_wrapper = Mesh(scaled_verts.flatten().tolist(),
                            f_np.flatten().tolist())
        mesh_wrapper.finalize(device=self._device)
        mesh = mesh_wrapper.mesh
        mesh.refit()

        geometry_id = self._next_id
        self._next_id += 1
        self._entries[geometry_id] = {
            "mesh": mesh,
            "scale": scale_key,
            "source_type": "usd",
            "identifier": str(usd_path),
        }
        if dedupe:
            self._usd_key_to_id[key] = geometry_id
        return geometry_id

    def get_mesh(self, geometry_id):
        """Return the warp.Mesh (BVH-ready) for this geometry."""
        return self._entries[geometry_id]["mesh"]

    def get_mesh_id(self, geometry_id):
        """Return the uint64 warp mesh id (suitable for writing into mesh_ids tensor)."""
        return self._entries[geometry_id]["mesh"].id

    def get_scale(self, geometry_id):
        """Return the 3-tuple scale baked into this geometry."""
        return self._entries[geometry_id]["scale"]

    def _load_source_mesh(self, type_name: str) -> wp.Mesh:
        """Load a world object's declared collision mesh without its URDF wrapper."""
        import trimesh

        mesh_path = get_object_mesh_path(type_name)
        tm = trimesh.load(mesh_path, force='mesh')

        vertices_flat = tm.vertices.flatten().tolist()
        faces_flat = tm.faces.flatten().tolist()

        mesh_wrapper = Mesh(vertices_flat, faces_flat)
        mesh_wrapper.finalize(device=self._device)
        return mesh_wrapper.mesh

    def _bake_scaled_mesh(self, source_mesh, scale):
        """Produce a new warp.Mesh whose points = source_mesh.points * scale, BVH refitted."""
        scaled_points = wp.zeros_like(source_mesh.points)
        wp.copy(scaled_points, source_mesh.points)

        scaled_mesh = wp.Mesh(scaled_points, source_mesh.indices)

        num_points = (source_mesh.points.size
                      if hasattr(source_mesh.points, 'size')
                      else len(source_mesh.points))
        wp.launch(
            kernel=_scale_mesh_points,
            dim=num_points,
            inputs=[source_mesh.points, wp.vec3(scale[0], scale[1], scale[2])],
            outputs=[scaled_mesh.points],
            device=self._device,
        )
        scaled_mesh.refit()
        return scaled_mesh
