"""Isaac Lab <-> fabrics-sim world bridge.

Scope:
  - ``register_override(name, vertices, faces, env_ids)``: register a USD/trimesh
    sourced geometry and swap it into a YAML-declared named slot for the given
    envs. Uses :meth:`WorldMeshesModel.register_override` underneath.
  - ``push_poses(name, root_state_w)``: per-step, convert Isaac Lab world-frame
    poses to the fabric's robot-base frame and write them into the fabric world.
    Graph-safe: no fancy indexing, pure tensor math on fixed-address tensors.
  - ``mark_env_reset(env_ids)``: flip ``reset_velocity_indicator`` for all slots
    in the given envs so the upcoming ``update_velocities`` zeros their velocity
    (teleport absorption). Uses fancy indexing — call OUTSIDE any captured CUDA
    graph.
  - Candidate pool + nearest-K working set (step 5): register many candidate
    objects per env, push their world-frame poses each step, call
    :meth:`refresh_nearest_k` to select the K closest and write them into the
    fabric world's dynamic slot band. Hysteresis prevents flicker at the
    K-boundary. Slot swaps set ``reset_velocity_indicator`` so velocity
    finite-diff across a swap produces zero instead of garbage.

Out of scope (future steps):
  - USD collision-prim extraction helper. For now callers pass raw (vertices,
    faces) arrays; a convenience wrapper that pulls from a USD prim will come
    when the Isaac Lab-side integration lands.

Frame convention:
  Isaac Lab's ``RigidObject.data.root_state_w`` gives world-frame poses. The
  fabric's robot sits at the robot-base-frame origin of each env. This bridge
  subtracts per-env origin (x, y, z) from the world pose and further subtracts
  ``robot_height`` from z. Quaternion convention is xyzw throughout.
"""

import torch


class IsaacLabObjectBridge:
    """Wires Isaac Lab object state into a :class:`WorldMeshesModel`."""

    def __init__(self, world_model, env_origins, robot_height=0.0, device='cuda:0',
                 num_candidates=0, hysteresis_radius=0.0, max_reach=0.0):
        """
        :param world_model: a constructed :class:`WorldMeshesModel` (YAML loaded).
            If ``num_candidates > 0``, the world must have been constructed with
            ``num_dynamic_slots > 0`` to reserve slots for the nearest-K output.
        :param env_origins: ``(batch_size, 3)`` float tensor of per-env world-frame
            origins. Must live on ``device`` at a fixed address (Isaac Lab caches
            this after scene setup).
        :param robot_height: float, z-offset of the robot base within its env.
        :param device: CUDA device string.
        :param num_candidates: int, size of the per-env candidate pool for the
            nearest-K selector. 0 disables the pool (override-only bridge).
        :param hysteresis_radius: float, distance bonus applied to currently-active
            candidates so they stay selected even if slightly beyond the K-boundary.
            Units match the robot-base-frame positions (meters). 0 = no hysteresis.
        :param max_reach: float, broad-phase cutoff distance in meters from the
            robot base. Candidates farther than this cannot be selected
            (unless fewer than K candidates are inside the sphere, in which case
            they fill the remaining slots but with no real collision impact).
            0 = disabled (all candidates eligible). Set this to slightly more
            than the robot's furthest reachable point so objects that can't
            possibly matter are excluded cheaply.
        """
        self.world = world_model
        self.device = device
        self.env_origins = env_origins
        self.robot_height = float(robot_height)
        # Per-name staging tensor for world->robot-frame poses; reused across steps
        # so the graph sees fixed addresses.
        self._pose_staging = {}

        self.num_candidates = num_candidates
        self.hysteresis_radius = float(hysteresis_radius)
        # max_reach <= 0 means broad-phase disabled; represented internally as
        # a very large value so the arithmetic mask becomes a no-op. Stored as
        # a plain float (not a tensor) — Python-level values captured into the
        # graph are fine as long as they don't change after capture.
        self.max_reach = float(max_reach) if max_reach > 0.0 else 1e9

        if num_candidates > 0:
            K = world_model.num_dynamic_slots
            assert K > 0, (
                "world_model.num_dynamic_slots must be > 0 to use the candidate pool. "
                "Construct WorldMeshesModel with num_dynamic_slots=K.")
            assert num_candidates >= K, (
                f"num_candidates ({num_candidates}) must be >= num_dynamic_slots ({K}).")

            B = world_model.batch_size
            # Candidate pool: fixed shape, updated in-place each step.
            self.candidate_mesh_ids = torch.zeros(
                B, num_candidates, dtype=torch.int64, device=device)
            self.candidate_transforms = torch.zeros(
                B, num_candidates, 7, dtype=torch.float32, device=device)
            self.candidate_transforms[:, :, 6] = 1.0  # identity quat
            # 1.0 where the pool slot holds a registered geometry, else 0.0.
            # Populated by register_candidate, read by refresh_nearest_k.
            self._candidate_present = torch.zeros(
                B, num_candidates, dtype=torch.float32, device=device)
            # Tracks which candidate slots are currently in the active set, for
            # hysteresis. 1.0 = active, 0.0 = not. Updated each refresh.
            self._active_mask = torch.zeros(
                B, num_candidates, dtype=torch.float32, device=device)
            # Records which candidate (by pool index) sat in each dynamic slot
            # last refresh. Swap detection compares this to the current top_idx
            # — using the candidate index rather than mesh_id so dedup-shared
            # geometries (many envs with the same "table" geometry) still
            # correctly flag swaps when the slot's CANDIDATE changes.
            # Initialized to -1 (no valid candidate) so the first refresh
            # triggers reset on every occupied slot.
            self._prev_dyn_candidate_idx = torch.full(
                (B, K), -1, dtype=torch.int64, device=device)
            # Scratch for per-candidate pose staging (world->robot frame).
            self._cand_pose_staging = torch.zeros(
                B, num_candidates, 7, dtype=torch.float32, device=device)
            # Per-candidate collision-active mask. 1.0 means "avoid this object
            # when it's in the dynamic slot band"; 0.0 means "ignore it" (e.g.
            # an object the policy wants to grasp). refresh_nearest_k gathers
            # this by top_idx each call so the dyn-slot mesh_indicator reflects
            # both presence and desired collision activity.
            self._candidate_collision_active = torch.ones(
                B, num_candidates, dtype=torch.float32, device=device)
            # Name → candidate_idx map, populated at registration via optional
            # name=. Lets callers address candidates by string instead of int
            # in APIs like set_candidate_collision_active.
            self._candidate_name_to_idx = {}
            # Dynamic slot band indices.
            self._dyn_start = world_model.max_objects_per_env - K
            self._dyn_end = world_model.max_objects_per_env

    def register_override(self, object_name, vertices, faces, env_ids=None):
        """Register geometry and swap it into a YAML-declared named slot.

        Call at scene setup / env reset, outside any captured CUDA graph. The
        swap triggers the world's ``reset_velocity_indicator`` for the affected
        slots, so the next ``update_velocities`` treats the geometry change as a
        pose discontinuity and outputs zero velocity that frame.

        :param object_name: str, must be a name declared in the world's YAML.
        :param vertices: ``(N, 3)`` array-like, triangle mesh vertices.
        :param faces: ``(M, 3)`` array-like, triangle mesh face indices.
        :param env_ids: iterable of int env indices, or ``None`` to override all envs.
        :return: ``geometry_id`` of the newly registered mesh.
        """
        geometry_id = self.world.geometry_registry.register_from_trimesh(vertices, faces)
        if env_ids is None:
            env_ids = range(self.world.batch_size)
        self.world.register_override(object_name, env_ids, geometry_id)
        return geometry_id

    def push_poses(self, object_name, root_state_w):
        """Write per-step Isaac Lab world-frame poses into the fabric world.

        Converts to robot-base frame (subtract env origin, subtract robot height)
        and copies into ``world.mesh_transforms`` via :meth:`set_transforms_tensor`.
        Uses a pre-allocated per-name staging tensor so all writes are in-place
        on fixed addresses — safe to call inside a captured CUDA graph.

        :param object_name: str, must be a name known to the world.
        :param root_state_w: ``(batch_size, 7)`` tensor in world frame, quaternion
            xyzw. Callers typically pass Isaac Lab's ``RigidObject.data.root_state_w[:, :7]``.
        """
        staging = self._pose_staging.get(object_name)
        if staging is None:
            staging = torch.zeros(
                self.world.batch_size, 7, dtype=torch.float32, device=self.device)
            self._pose_staging[object_name] = staging

        # In-place writes so the captured graph sees fixed addresses and no temps.
        staging[:, :3].copy_(root_state_w[:, :3])
        staging[:, :3].sub_(self.env_origins)
        staging[:, 2].sub_(self.robot_height)
        staging[:, 3:7].copy_(root_state_w[:, 3:7])

        self.world.set_transforms_tensor(object_name, staging)

    def mark_env_reset(self, env_ids):
        """Signal that the given envs just reset — zero their object velocities.

        Writes 1.0 into ``world.reset_velocity_indicator[env_ids, :]`` via fancy
        indexing. Call OUTSIDE any captured CUDA graph; the graph's replay of
        ``update_velocities`` consumes and auto-zeroes the indicator inside the
        captured region.

        :param env_ids: iterable of int env indices, or a 1D int tensor.
        """
        self.world.reset_velocity_indicator[env_ids, :] = 1.0

    # ------------------------------------------------------------------------
    # Candidate pool / nearest-K working set
    # ------------------------------------------------------------------------

    def register_candidate(self, candidate_idx, vertices, faces,
                           env_ids=None, name=None):
        """Register a trimesh geometry into a candidate pool slot.

        Call at scene setup. Populates ``candidate_mesh_ids[env, candidate_idx]``
        for the given envs so ``refresh_nearest_k`` can promote this candidate
        into the fabric's dynamic slot band when it's close enough. If ``name``
        is supplied, the candidate becomes addressable by that string in later
        APIs (e.g. :meth:`set_candidate_collision_active`).

        :param candidate_idx: int, slot in the candidate pool ``[0, num_candidates)``.
        :param vertices: ``(N, 3)`` array-like.
        :param faces: ``(M, 3)`` array-like.
        :param env_ids: iterable of env indices, or ``None`` for all envs.
        :param name: optional str, addresses this candidate by name in later calls.
        :return: ``geometry_id`` of the newly registered mesh.
        """
        geometry_id = self.world.geometry_registry.register_from_trimesh(
            vertices, faces)
        return self._wire_candidate_geometry(
            candidate_idx, geometry_id, env_ids, name)

    def register_candidate_from_usd(self, candidate_idx, mesh_prim,
                                    scale=(1.0, 1.0, 1.0), usd_path=None,
                                    env_ids=None, name=None):
        """Register a USD-sourced geometry into a candidate pool slot.

        Parallels :meth:`register_candidate` but pulls ``(vertices, faces)``
        from a USD mesh prim via ``geometry_registry.register_from_usd`` —
        the dedup key is ``(usd_path, scale)`` so many scene-graph instances
        of the same asset share one BVH.

        :param candidate_idx: int, slot in the candidate pool.
        :param mesh_prim: ``UsdGeom.Mesh`` or raw ``Usd.Prim`` (same as
            :func:`extract_collision_mesh` accepts).
        :param scale: 3-tuple, per-axis scale baked into mesh points.
        :param usd_path: str identifying the asset for dedup (defaults to
            the prim's scene-graph path; pass a shared identifier for
            cross-instance dedup).
        :param env_ids: iterable of env indices, or ``None`` for all envs.
        :param name: optional str, addresses this candidate by name in later calls.
        :return: ``geometry_id`` of the newly registered mesh.
        """
        geometry_id = self.world.geometry_registry.register_from_usd(
            mesh_prim, scale=scale, usd_path=usd_path)
        return self._wire_candidate_geometry(
            candidate_idx, geometry_id, env_ids, name)

    def _wire_candidate_geometry(self, candidate_idx, geometry_id, env_ids, name):
        """Shared bookkeeping for all register_candidate_* entry points.

        Writes the mesh_id + presence for the given envs, and binds the
        optional name → candidate_idx mapping. Must run outside any captured
        CUDA graph (uses Python-int fancy indexing).
        """
        assert self.num_candidates > 0, \
            "Bridge was constructed with num_candidates=0; candidate pool is disabled."
        assert 0 <= candidate_idx < self.num_candidates, \
            f"candidate_idx={candidate_idx} out of range [0, {self.num_candidates})"

        mesh_id = self.world.geometry_registry.get_mesh_id(geometry_id)

        if env_ids is None:
            env_ids = range(self.world.batch_size)
        for env_id in env_ids:
            env_id = int(env_id)
            self.candidate_mesh_ids[env_id, candidate_idx] = mesh_id
            self._candidate_present[env_id, candidate_idx] = 1.0

        if name is not None:
            self._bind_candidate_name(name, candidate_idx)
        return geometry_id

    def _bind_candidate_name(self, name, candidate_idx):
        """Add or validate a name → candidate_idx binding.

        Raises ValueError on conflict:
          - name already bound to a different candidate_idx.
          - candidate_idx already has a different name bound.
        Idempotent on re-binding the same (name, idx) pair.
        """
        existing_idx = self._candidate_name_to_idx.get(name)
        if existing_idx is not None:
            if existing_idx != candidate_idx:
                raise ValueError(
                    f"Candidate name '{name}' is already bound to "
                    f"candidate_idx {existing_idx}; cannot rebind to "
                    f"{candidate_idx}.")
            return  # same (name, idx) — no-op

        for bound_name, bound_idx in self._candidate_name_to_idx.items():
            if bound_idx == candidate_idx:
                raise ValueError(
                    f"candidate_idx {candidate_idx} is already bound to name "
                    f"'{bound_name}'; cannot add a second name '{name}'.")
        self._candidate_name_to_idx[name] = candidate_idx

    def _resolve_candidate(self, candidate):
        """Accept either a candidate name or an int candidate_idx; return int."""
        if isinstance(candidate, str):
            if candidate not in self._candidate_name_to_idx:
                raise ValueError(
                    f"Unknown candidate name '{candidate}'. Known: "
                    f"{sorted(self._candidate_name_to_idx)}")
            return self._candidate_name_to_idx[candidate]
        return int(candidate)

    def set_candidate_collision_active(self, candidate, env_ids=None,
                                       active=True):
        """Toggle whether a candidate is considered for collision avoidance.

        When set to False, if the candidate is currently promoted into a
        dynamic slot, that slot's ``mesh_indicator`` will be written as 0
        on the next :meth:`refresh_nearest_k` call — so the fabric's
        collision kernel skips it. The candidate still participates in
        nearest-K selection and pose/velocity tracking; only the final
        collision-response decision is suppressed.

        Setup-or-runtime: safe to call once at scene construction (e.g. to
        mark a distractor non-colliding for the whole rollout) or every
        step (e.g. toggle a grasped object off / on with the policy).
        MUST be called OUTSIDE any captured CUDA graph — uses fancy indexing.
        The captured graph's ``refresh_nearest_k`` will read the updated
        ``_candidate_collision_active`` on the next replay.

        :param candidate: str (name set via register_candidate(..., name=...))
            OR int candidate_idx.
        :param env_ids: iterable of env indices, or ``None`` for all envs.
        :param active: True to include in collision, False to exclude.
        """
        assert self.num_candidates > 0, \
            "Bridge was constructed with num_candidates=0; candidate pool is disabled."
        candidate_idx = self._resolve_candidate(candidate)
        val = 1.0 if active else 0.0
        if env_ids is None:
            self._candidate_collision_active[:, candidate_idx] = val
        else:
            for e in env_ids:
                self._candidate_collision_active[int(e), candidate_idx] = val

    def set_named_collision_active(self, object_name, env_ids=None,
                                   active=True):
        """Toggle collision activity on a YAML-declared (or ``add_object``)
        named slot in the fabric world.

        Unlike dynamic candidate-pool slots (whose indicator gets overwritten
        every ``refresh_nearest_k`` from ``_candidate_collision_active``),
        named-world slots are left alone by refresh — a direct write to
        ``world.mesh_indicator`` sticks. This method is a typed convenience
        wrapper around that write plus a name lookup.

        MUST be called OUTSIDE any captured CUDA graph.

        :param object_name: str, name registered via :meth:`WorldMeshesModel.add_object`
            (typically loaded from the world YAML).
        :param env_ids: iterable of env indices, or ``None`` for all envs
            that have a slot for this object.
        :param active: True to include in collision, False to exclude.
        """
        slot_map = getattr(self.world, '_object_slot_map', None)
        if slot_map is None or object_name not in slot_map:
            raise ValueError(
                f"Unknown named object '{object_name}'. Known: "
                f"{sorted((slot_map or {}).keys())}")
        val = 1 if active else 0
        env_to_slot = dict(slot_map[object_name])
        if env_ids is None:
            env_ids = env_to_slot.keys()
        for e in env_ids:
            e = int(e)
            if e not in env_to_slot:
                raise ValueError(
                    f"Object '{object_name}' is not in env {e}; known envs: "
                    f"{sorted(env_to_slot.keys())}")
            self.world.mesh_indicator[e, env_to_slot[e]] = val

    def push_candidate_poses(self, candidate_idx, root_state_w):
        """Write fresh world-frame poses for a single candidate across all envs.

        Converts to robot-base frame in-place into the candidate pool. Graph-safe.
        For large pools, prefer :meth:`push_all_candidate_poses` — one batched
        tensor op instead of a Python loop.

        :param candidate_idx: int, slot in the candidate pool.
        :param root_state_w: ``(batch_size, 7)`` tensor, world frame, quat xyzw.
        """
        staging = self._cand_pose_staging[:, candidate_idx, :]
        staging[:, :3].copy_(root_state_w[:, :3])
        staging[:, :3].sub_(self.env_origins)
        staging[:, 2].sub_(self.robot_height)
        staging[:, 3:7].copy_(root_state_w[:, 3:7])
        self.candidate_transforms[:, candidate_idx, :].copy_(staging)

    def push_all_candidate_poses(self, root_state_w_all):
        """Write fresh world-frame poses for ALL candidates in one batched op.

        Replaces a Python loop of per-candidate ``push_candidate_poses`` calls
        with four in-place tensor ops on fixed-address slices. At pool size C
        this cuts ~4*C kernel launches down to 4 — meaningful once C > ~20.

        Frame conversion math is identical to ``push_candidate_poses``: subtract
        per-env origin from x/y/z, subtract robot_height from z, carry quat
        through unchanged. ``env_origins`` of shape ``(B, 3)`` broadcasts across
        the candidate axis via ``unsqueeze(1)``.

        :param root_state_w_all: ``(batch_size, num_candidates, 7)`` tensor in
            world frame, quat xyzw. Must be on ``device`` at a stable address if
            this method is called inside a captured CUDA graph.
        """
        assert root_state_w_all.shape == self.candidate_transforms.shape, (
            f"expected shape {tuple(self.candidate_transforms.shape)}, "
            f"got {tuple(root_state_w_all.shape)}")

        self.candidate_transforms[:, :, :3].copy_(root_state_w_all[:, :, :3])
        # env_origins: (B, 3) -> (B, 1, 3) broadcast-sub across C
        self.candidate_transforms[:, :, :3].sub_(self.env_origins.unsqueeze(1))
        self.candidate_transforms[:, :, 2].sub_(self.robot_height)
        self.candidate_transforms[:, :, 3:7].copy_(root_state_w_all[:, :, 3:7])

    def refresh_nearest_k(self):
        """Pick the K nearest candidates per env and write them into the fabric's
        dynamic slot band. Must be called each step, inside or outside the CUDA
        graph — all ops are shape-fixed, in-place, no fancy indexing.

        Distance metric: norm of the candidate's robot-frame position (the robot
        base is at the origin of the robot-base frame). Hysteresis: currently-active
        candidates get a distance bonus of ``hysteresis_radius``, so a candidate
        must move farther than a fresh candidate by at least that margin before
        being dropped.

        Swap handling: when a dynamic slot's mesh_id changes between refreshes,
        ``reset_velocity_indicator`` is set to 1.0 for that slot so the next
        ``update_velocities`` absorbs the pose discontinuity (zero velocity
        instead of a finite-diff between two different candidates' poses).
        """
        assert self.num_candidates > 0, \
            "refresh_nearest_k requires num_candidates > 0"

        K = self.world.num_dynamic_slots
        # Distance from origin = norm(position).
        pos = self.candidate_transforms[:, :, :3]
        dist = pos.norm(dim=-1)  # (B, C)

        # Arithmetic masking (instead of torch.where). All masks are fixed-address
        # float tensors; the final expression is pure arithmetic on fixed shapes,
        # captured cleanly:
        #   - Inactive pool slots (no geometry registered) get +1e10 to exclude.
        #   - Currently-active candidates get -hysteresis_radius so they "stick".
        #   - Broad-phase: candidates beyond max_reach get +1e10 to exclude.
        #     When max_reach was constructed <= 0, it's stored as 1e9 so the
        #     out_of_reach mask is effectively never set (no-op).
        absent_mask = 1.0 - self._candidate_present
        out_of_reach = (dist > self.max_reach).float()
        effective_dist = (dist
                          + absent_mask * 1e10
                          + out_of_reach * 1e10
                          - self.hysteresis_radius * self._active_mask)

        # Top-K smallest distances. Fixed shape out = graph-safe.
        _, top_idx = torch.topk(effective_dist, K, dim=1, largest=False)  # (B, K)

        # Sort indices ascending so a stable candidate set produces a stable
        # slot assignment — otherwise topk's distance-order causes slot
        # reorderings every time two candidates cross in rank, which would
        # zero their velocity every frame. With sorted indices, slot s always
        # holds the candidate with the s-th smallest *index* among the top-K;
        # the set changes only when a candidate enters or leaves the top-K.
        top_idx, _ = torch.sort(top_idx, dim=1)

        # Gather the selected mesh_ids and transforms.
        selected_mesh_ids = torch.gather(self.candidate_mesh_ids, 1, top_idx)  # (B, K)
        idx7 = top_idx.unsqueeze(-1).expand(-1, -1, 7)
        selected_transforms = torch.gather(self.candidate_transforms, 1, idx7)  # (B, K, 7)

        # Swap detection: any dynamic slot whose CANDIDATE (by pool index)
        # changed needs a velocity reset so finite-diff across the swap doesn't
        # produce garbage. Comparing mesh_id would miss swaps between
        # dedup-shared geometries (two candidates with the same mesh but
        # different per-env poses). In-place clamp_min_ ORs the change flag
        # into any indicator the caller may have set externally.
        changed = (top_idx != self._prev_dyn_candidate_idx).float()  # (B, K)
        self.world.reset_velocity_indicator[:, self._dyn_start:self._dyn_end].clamp_min_(changed)

        # Write into the fabric world's dynamic slot band (fixed-address slices).
        self.world.mesh_ids[:, self._dyn_start:self._dyn_end].copy_(selected_mesh_ids)
        self.world.mesh_transforms[:, self._dyn_start:self._dyn_end].copy_(selected_transforms)
        # mesh_indicator reflects (presence AND collision-active):
        #   - presence: slot holds a real mesh (mesh_id != 0)
        #   - collision-active: caller hasn't toggled this candidate off
        #     (set_candidate_collision_active(..., active=False))
        # Gather the per-candidate active mask by the selected indices, then
        # multiply with presence. Both ops are fixed-shape → graph-safe.
        active_gathered = torch.gather(
            self._candidate_collision_active, 1, top_idx)  # (B, K)
        presence = (selected_mesh_ids != 0).to(torch.float32)
        self.world.mesh_indicator[:, self._dyn_start:self._dyn_end].copy_(
            (presence * active_gathered).to(torch.int64))

        # Remember which candidate populated each slot so next refresh can
        # detect swaps.
        self._prev_dyn_candidate_idx.copy_(top_idx)

        # Update active_mask: 1 at the chosen candidate indices, 0 elsewhere.
        # scatter_ is graph-safe (fixed shape, fixed dim argument).
        self._active_mask.zero_()
        self._active_mask.scatter_(
            1, top_idx,
            torch.ones_like(top_idx, dtype=torch.float32))
