"""Runtime visualization of the fabric collision spheres baked into a robot USD.

``scripts/build_fabrics_delta.py`` bakes one hidden,
visual-only sphere frame per fabric collision sphere into a
``FabricCollisionSpheres`` scope under each link. ``FabricSphereViz`` toggles
their visibility, recolors them by signed distance (green = clear, red =
penetrating), and can optionally drive world-space overlay spheres from the
fabric ``body_points`` taskmap, e.g. to watch how the fabric behaves during
dextrah policy playback::

    viz = FabricSphereViz.from_fabric(
        stage, robot_prim_paths, fabric, world_overlay=True)
    viz.set_visible(True)
    while running:
        ...                              # step the policy / fabric
        viz.set_world_positions(body_points_world)
        viz.update(fabric.signed_distance)

Visibility and coloring are driven with plain pxr USD edits so this helper does
not depend on deprecated visualizer wrappers. Coloring is per-prim
``displayColor``.

Note on instancing: the sphere scope is authored OUTSIDE the importer's
visuals/collisions prototype subtrees. Each sphere frame can be an instanceable
Xform with writable root primvars, as long as the robot itself is referenced
(not instanced). If a consumer instances the whole robot across envs, call Isaac
Lab's ``make_uninstanceable`` on the sphere scope first.

pxr is imported lazily inside the methods (not at module top) so this module is
safe to import before the simulator app boots.
"""

import numpy as np

SPHERE_SCOPE = "FabricCollisionSpheres"
SPHERE_GEOMETRY_NAME = "geometry"


def _to_numpy(value, dtype=np.float32):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _marker_indices_from_distances(distances, color_bins, engage_depth):
    try:
        import torch
    except Exception:
        torch = None

    # Bins 0..(color_bins-2) ramp over (0, engage_depth]; the final bin fires
    # ONLY on negative distance so max color means actual penetration.
    if torch is not None and isinstance(distances, torch.Tensor):
        dists = distances.detach().reshape(-1)
        t = 1.0 - torch.clamp(dists / float(engage_depth), 0.0, 1.0)
        indices = torch.round(t * (color_bins - 2)).to(torch.int32)
        indices[dists < 0.0] = color_bins - 1
        return indices.cpu().numpy()
    dists = np.asarray(distances, dtype=np.float32).reshape(-1)
    t = 1.0 - np.clip(dists / float(engage_depth), 0.0, 1.0)
    indices = np.rint(t * (color_bins - 2)).astype(np.int32)
    indices[dists < 0.0] = color_bins - 1
    return indices


def _sphere_geometry(prim):
    if prim.GetTypeName() == "Sphere":
        return prim
    child = prim.GetChild(SPHERE_GEOMETRY_NAME)
    if child and child.IsValid() and child.GetTypeName() == "Sphere":
        return child
    return None


def _is_baked_sphere_frame(prim, scope=SPHERE_SCOPE):
    return (
        prim.GetParent().GetName() == scope
        and prim.GetTypeName() in ("Sphere", "Xform")
        and _sphere_geometry(prim) is not None
    )


def _display_color_attr(prim):
    from pxr import Sdf, UsdGeom

    return (
        UsdGeom.PrimvarsAPI(prim)
        .CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray)
        .GetAttr()
    )


def _effective_sphere_radius(prim):
    """Return composed geometry radius multiplied by local uniform scale."""
    from pxr import Gf, Usd, UsdGeom

    geom = _sphere_geometry(prim)
    radius = 0.0
    if geom is not None:
        radius = float(UsdGeom.Sphere(geom).GetRadiusAttr().Get() or 0.0)
    xf = Gf.Transform(UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default()))
    scale = xf.GetScale()
    uniform_scale = (abs(scale[0]) + abs(scale[1]) + abs(scale[2])) / 3.0
    return radius * uniform_scale


class FabricSphereViz:
    """Toggle/recolor the baked fabric collision spheres on a USD stage.

    :param stage: the ``Usd.Stage`` holding the (referenced) robot(s).
    :param robot_prim_paths: per-env robot root prim paths, e.g.
        ``["/World/envs/env_0/Robot", ...]``. The baked spheres are discovered
        beneath each.
    :param sphere_frames: collision-sphere frame names in fabric order (use
        ``from_fabric`` to take them from ``fabric.collision_sphere_frames``).
    :param scope: name of the per-link scope holding the baked spheres.
    :param use_prim_view: kept for backwards compatibility; ignored.
    :param world_overlay: keep baked link-local spheres hidden and create a
        visible world-space overlay through Isaac Lab visualization markers.
        Use this when positions are driven every frame from fabric
        ``body_points``.
    :param overlay_root: point-instancer prim path for world-space overlay
        spheres.
    """

    def __init__(
        self,
        stage,
        robot_prim_paths,
        sphere_frames,
        scope=SPHERE_SCOPE,
        use_prim_view=False,
        world_overlay=False,
        overlay_root="/World/FabricCollisionSphereViz",
    ):
        from pxr import Usd, UsdGeom

        self._stage = stage
        self._frames = list(sphere_frames)
        self._num_envs = len(robot_prim_paths)
        self._num_frames = len(self._frames)
        self._color_attrs = []  # [env][j] -> displayColor attr (or None), ordered
        self._vis_attrs = []  # [env][j] -> visibility attr (or None)
        self._source_prims = []  # [env][j] -> baked sphere prim (or None)
        self._paths = []  # flat list of bound sphere prim paths (for the view)
        self._flat_indices = []  # flat env-major frame indices matching _paths
        self._flat_radii = []  # flat per-bound-sphere radii matching _paths
        for env_i, root in enumerate(robot_prim_paths):
            by_name = {}
            root_prim = stage.GetPrimAtPath(root)
            if root_prim and root_prim.IsValid():
                for prim in Usd.PrimRange(root_prim):
                    if _is_baked_sphere_frame(prim, scope):
                        by_name[prim.GetName()] = prim
            colors, viss = [], []
            prims = []
            for f in self._frames:
                prim = by_name.get(f)
                if prim is None:
                    colors.append(None)
                    viss.append(None)
                    prims.append(None)
                    continue
                colors.append(_display_color_attr(prim))
                viss.append(UsdGeom.Imageable(prim).GetVisibilityAttr())
                prims.append(prim)
                self._paths.append(prim.GetPath().pathString)
                self._flat_indices.append(env_i * self._num_frames + len(colors) - 1)
                radius = _effective_sphere_radius(prim)
                self._flat_radii.append(float(radius if radius > 0.0 else 0.02))
            self._color_attrs.append(colors)
            self._vis_attrs.append(viss)
            self._source_prims.append(prims)
        self._visible = False
        self._use_prim_view = False
        self._world_overlay = bool(world_overlay)
        self._overlay_root = overlay_root.rstrip("/")
        self._overlay_markers = None
        self._overlay_positions = None
        self._overlay_marker_indices = None
        self._overlay_last_positions = None
        self._overlay_color_bins = 16
        self._flat_index_tensors = {}

    def _hide_source_prims(self):
        from pxr import UsdGeom

        for env in self._vis_attrs:
            for attr in env:
                if attr is not None:
                    attr.Set(UsdGeom.Tokens.invisible)

    @classmethod
    def from_fabric(cls, stage, robot_prim_paths, fabric, **kwargs):
        """Build from a fabric, taking the sphere order from
        ``fabric.collision_sphere_frames``."""
        return cls(stage, robot_prim_paths, fabric.collision_sphere_frames, **kwargs)

    @property
    def num_found(self):
        """Number of baked spheres successfully bound (summed over envs)."""
        return len(self._paths)

    def _ensure_overlay(self):
        """Create the Isaac Lab marker overlay mirroring baked spheres."""
        if not self._world_overlay or self._overlay_markers is not None:
            return
        if not self._flat_radii:
            return
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        # Last bin reserved for actual penetration (magenta); see
        # _marker_indices_from_distances.
        markers = {}
        for idx in range(self._overlay_color_bins - 1):
            t = idx / float(self._overlay_color_bins - 2)
            markers[f"sphere_{idx:02d}"] = sim_utils.SphereCfg(
                radius=1.0,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(t, 1.0 - t, 0.0)),
            )
        markers[f"sphere_{self._overlay_color_bins - 1:02d}"] = sim_utils.SphereCfg(
            radius=1.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 1.0)),
        )
        cfg = VisualizationMarkersCfg(
            prim_path=self._overlay_root,
            markers=markers,
        )
        self._overlay_markers = VisualizationMarkers(cfg)

        radii = np.asarray(self._flat_radii, dtype=np.float32)
        scales = radii.reshape(-1, 1)
        self._overlay_scales = np.repeat(scales, 3, axis=1).astype(np.float32)
        self._overlay_positions = np.zeros((len(radii), 3), dtype=np.float32)
        self._overlay_marker_indices = np.zeros(len(radii), dtype=np.int32)
        self._overlay_markers.visualize(
            translations=self._overlay_positions,
            scales=self._overlay_scales,
            marker_indices=self._overlay_marker_indices,
        )
        self._overlay_markers.set_visibility(self._visible)
        self._hide_source_prims()

    def _set_overlay_positions(self, positions):
        positions = _to_numpy(positions).reshape(-1, 3)
        if positions.shape[0] != len(self._flat_radii):
            raise ValueError(
                "positions count does not match overlay marker count; got "
                f"{positions.shape[0]}, expected {len(self._flat_radii)}"
            )
        self._overlay_last_positions = positions
        self._overlay_positions = positions
        self._overlay_markers.visualize(translations=self._overlay_positions)

    def _update_overlay_colors(self, signed_distances, engage_depth):
        marker_indices = _marker_indices_from_distances(
            signed_distances, self._overlay_color_bins, engage_depth
        )
        if marker_indices.shape[0] != len(self._flat_radii):
            raise ValueError(
                "signed_distances count does not match overlay marker count; "
                f"got {marker_indices.shape[0]}, expected {len(self._flat_radii)}"
            )
        if np.array_equal(marker_indices, self._overlay_marker_indices):
            return
        self._overlay_marker_indices = marker_indices
        self._overlay_markers.visualize(marker_indices=self._overlay_marker_indices)

    def _overlay_position_error(self, positions):
        if self._overlay_last_positions is None:
            return float("nan")
        positions = _to_numpy(positions).reshape(-1, 3)
        if positions.shape != self._overlay_last_positions.shape:
            raise ValueError(
                "positions shape does not match last overlay marker update; "
                f"got {positions.shape}, expected "
                f"{self._overlay_last_positions.shape}"
            )
        return float(np.linalg.norm(positions - self._overlay_last_positions, axis=1).max())

    def _active_paths(self):
        if self._world_overlay:
            return []
        return self._paths

    def _active_color_attrs(self):
        if self._world_overlay:
            return []
        return self._color_attrs

    def set_visible(self, visible=True):
        """Show or hide every bound sphere."""
        from pxr import UsdGeom

        self._visible = visible
        if self._world_overlay:
            self._ensure_overlay()
            # Keep the baked link-local prims hidden. They are source metadata
            # for radii/order, while the overlay carries the runtime visuals.
            self._hide_source_prims()
            if self._overlay_markers is not None:
                self._overlay_markers.set_visibility(visible)
            return

        tok = UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible
        for env in self._vis_attrs:
            for attr in env:
                if attr is not None:
                    attr.Set(tok)

    def _select_bound_positions(self, positions):
        """Return positions filtered/reordered to match ``self._paths``."""
        try:
            import torch
        except Exception:
            torch = None

        pos = positions
        if hasattr(pos, "detach"):
            pos_t = pos.detach()
        elif torch is not None:
            pos_t = torch.as_tensor(pos)
        else:
            pos_t = pos

        if hasattr(pos_t, "reshape"):
            pos_t = pos_t.reshape(-1, 3)
        if hasattr(pos_t, "shape"):
            n = int(pos_t.shape[0])
        else:
            n = len(pos_t)

        expected_full = self._num_envs * self._num_frames
        if n == len(self._paths):
            bound_pos = pos_t
        elif n == expected_full:
            if torch is not None and hasattr(pos_t, "device"):
                idx = self._flat_index_tensor(pos_t.device)
                bound_pos = pos_t.index_select(0, idx)
            else:
                bound_pos = [pos_t[i] for i in self._flat_indices]
        else:
            raise ValueError(
                "positions must have num_found, num_envs*num_frames, or "
                f"num_envs*num_frames*3 entries; got {n} rows for "
                f"{len(self._paths)} bound spheres and {expected_full} frames"
            )
        return bound_pos

    def _select_bound_values(self, values):
        """Return scalar values filtered/reordered to match ``self._paths``."""
        try:
            import torch
        except Exception:
            torch = None

        val = values
        if hasattr(val, "detach"):
            val_t = val.detach()
        elif torch is not None:
            val_t = torch.as_tensor(val)
        else:
            val_t = val

        if hasattr(val_t, "reshape"):
            val_t = val_t.reshape(-1)
        n = int(val_t.shape[0]) if hasattr(val_t, "shape") else len(val_t)
        expected_full = self._num_envs * self._num_frames
        if n == len(self._paths):
            return val_t
        if n == expected_full:
            if torch is not None and hasattr(val_t, "device"):
                idx = self._flat_index_tensor(val_t.device)
                return val_t.index_select(0, idx)
            return [val_t[i] for i in self._flat_indices]
        raise ValueError(
            "values must have num_found or num_envs*num_frames entries; got "
            f"{n} values for {len(self._paths)} bound spheres and "
            f"{expected_full} frames"
        )

    def _flat_index_tensor(self, device):
        import torch

        key = str(device)
        idx = self._flat_index_tensors.get(key)
        if idx is None or idx.device != device:
            idx = torch.tensor(self._flat_indices, device=device, dtype=torch.long)
            self._flat_index_tensors[key] = idx
        return idx

    def set_world_positions(self, positions):
        """Move baked sphere prims to stage-world positions.

        Normally the spheres are authored under robot links. This method lets
        the runtime drive the baked sphere prims from the fabric ``body_points``
        taskmap while preserving their USD identity/materials.

        ``positions`` may be shaped ``(num_envs, num_frames, 3)``, flattened as
        ``(num_envs * num_frames, 3)``, or already filtered to the bound paths
        as ``(num_found, 3)``.
        """
        if not self._paths:
            return
        bound_pos = self._select_bound_positions(positions)
        if self._world_overlay:
            self._ensure_overlay()
            if self._overlay_markers is not None:
                self._set_overlay_positions(bound_pos)
            return

        # Write authored USD xforms directly for positions. The per-prim xform
        # ops are slower but deterministic for these debug spheres.
        from pxr import Gf, Usd, UsdGeom

        if hasattr(bound_pos, "detach"):
            bound_pos = bound_pos.detach().cpu().tolist()
        for path, xyz in zip(self._active_paths(), bound_pos):
            prim = self._stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                continue
            parent = prim.GetParent()
            parent_world = UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
            local = parent_world.GetInverse().Transform(
                Gf.Vec3d(float(xyz[0]), float(xyz[1]), float(xyz[2]))
            )
            xform = UsdGeom.Xformable(prim)
            translate_ops = [
                op
                for op in xform.GetOrderedXformOps()
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
            ]
            if translate_ops:
                translate_ops[0].Set(local)
            else:
                xform.AddTranslateOp().Set(local)

    def max_world_position_error(self, positions):
        """Return max USD-composed world-position error for bound spheres."""
        if not self._paths:
            return float("nan")
        bound_pos = self._select_bound_positions(positions)
        if self._world_overlay:
            self._ensure_overlay()
            if self._overlay_markers is not None:
                return self._overlay_position_error(bound_pos)
            return float("nan")
        if hasattr(bound_pos, "detach"):
            bound_pos = bound_pos.detach().cpu().tolist()

        from pxr import Usd, UsdGeom

        max_err2 = 0.0
        for path, xyz in zip(self._active_paths(), bound_pos):
            prim = self._stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                continue
            actual = (
                UsdGeom.Xformable(prim)
                .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                .ExtractTranslation()
            )
            dx = float(actual[0]) - float(xyz[0])
            dy = float(actual[1]) - float(xyz[1])
            dz = float(actual[2]) - float(xyz[2])
            max_err2 = max(max_err2, dx * dx + dy * dy + dz * dz)
        return max_err2**0.5

    def update(self, signed_distances, engage_depth=0.1):
        """Recolor each sphere by signed distance: green (>= engage_depth) ->
        red (0 or penetrating). ``signed_distances`` is a (num_envs,
        num_spheres) array/tensor ordered to match ``sphere_frames``."""
        if self._world_overlay:
            self._ensure_overlay()
            if self._overlay_markers is not None:
                self._update_overlay_colors(
                    self._select_bound_values(signed_distances), engage_depth
                )
            return
        from pxr import Gf, Vt

        sd = signed_distances
        if hasattr(sd, "detach"):
            sd = sd.detach().cpu()
        color_attrs = self._active_color_attrs()
        for i in range(len(color_attrs)):
            row = sd[i]
            for j, attr in enumerate(color_attrs[i]):
                if attr is None:
                    continue
                d = float(row[j])
                t = 1.0 - max(0.0, min(1.0, d / engage_depth))
                attr.Set(Vt.Vec3fArray([Gf.Vec3f(t, 1.0 - t, 0.0)]))
