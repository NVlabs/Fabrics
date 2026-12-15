# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.                          
                                                                                                     
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

import os

import torch
import yaml

from fabrics_sim.fabric_terms.fabric_term import BaseFabricTerm

class Attractor(BaseFabricTerm):
    """
    Implements a fabric attractor term.
    """
    def __init__(self, is_forcing_policy, params, device, graph_capturable):
        """
        Constructor.
        -----------------------------
        @param is_forcing_policy: indicates whether the acceleration policy
                                  will be forcing (as opposed to geometric).
        """
        super().__init__(is_forcing_policy, params, device, graph_capturable=graph_capturable)
        
        # Allocating for a few signals so we can calculate once and reuse
        # in the forward pass.
        self.position_error = None
        self._damping_position = None

        # Turn some gains into tensors
        is_list = isinstance(self.params['min_isotropic_mass'], list)
        if is_list:
            self.params['min_isotropic_mass'] = torch.tensor(self.params['min_isotropic_mass'],
                                                             device=device)
            self.params['max_isotropic_mass'] = torch.tensor(self.params['max_isotropic_mass'],
                                                             device=device)
            self.params['conical_gain'] = torch.tensor(self.params['conical_gain'],
                                                             device=device)

            if is_forcing_policy:
                self.params['damping'] = torch.tensor(self.params['damping'],
                                                      device=device)

        self.ones_like_x = None

        # Velocity limit (forcing policies only). The commanded acceleration is
        # projected so the velocity one step of it would reach stays within
        # velocity_max, capping the attractor-space speed. Two modes select how
        # "speed" is measured:
        #   'per_coordinate' (default) — |ẋ_i| capped independently per coordinate.
        #   'grouped_l2'               — the L2 norm of each group of
        #       'speed_control_group_dim' consecutive coordinates (e.g. a stacked
        #       xyz point) is capped, so the cap bounds a point's Cartesian speed
        #       in any direction rather than the L∞ box a per-coordinate cap gives.
        # A forcing attractor MUST declare 'speed_control' (bool); when True it
        # must also declare 'velocity_max' and 'speed_scale' (and
        # 'speed_control_group_dim' for grouped_l2).
        # Validated here so a misconfigured attractor fails at construction.
        #
        # The effective cap is a product of three independent factors:
        #     velocity_max (YAML) * speed_scale * decimation_scale
        # 'speed_scale' in (0, 1] derates the caps below their theoretical limits.
        # It is required rather than defaulted so every enabled attractor states
        # its derating outright (1.0 = none). It seeds the scale so a standalone
        # run needs no caller, and set_speed_scale() *replaces* it rather than
        # compounding — a consumer
        # that anneals or randomizes speed owns the whole factor, so its schedule
        # cannot silently multiply with the YAML value. It also accepts a
        # per-environment tensor for domain randomization. 'decimation_scale'
        # accumulates rescale_velocity_max() calls, which account for decimated
        # integration and are deliberately multiplicative.
        #
        # Both scales are device tensors and the cap is recomputed from the
        # immutable base every eval, so repeated updates neither drift nor alias:
        # attractors sharing one YAML block (e.g. a robot's left/right arms) hold
        # their own scale state. Buffers materialize lazily once the
        # attractor-space dimension and batch size are known (first force eval).
        if is_forcing_policy:
            self._validate_speed_control_params()
        self._speed_control = is_forcing_policy and bool(self.params['speed_control'])
        self._speed_control_mode = None
        self._speed_control_group_dim = None
        # Scales requested before the buffers exist; applied when they are built.
        # Once built these become fixed-address tensors updated in place.
        self._pending_speed_scale = 1.
        self._pending_decimation_scale = 1.
        if self._speed_control:
            self._speed_control_mode = (
                self.params['speed_control_mode']
                if 'speed_control_mode' in self.params else 'per_coordinate')
            if self._speed_control_mode == 'grouped_l2':
                self._speed_control_group_dim = int(self.params['speed_control_group_dim'])
            self._pending_speed_scale = float(self.params['speed_scale'])
        self._velocity_max_base = None
        self._speed_scale = None
        self._decimation_scale = None
        self._num_groups = None
        # Integration step, needed to know which velocity the commanded
        # acceleration would reach. Pushed down by the owning fabric; stays None
        # for a term without speed control, which never reads it.
        self._timestep = None

    def set_timestep(self, timestep):
        """Record the integration step the velocity limit is sized for.

        The limit projects the velocity one step of the commanded acceleration
        would reach, so it has to know the step. Stored rather than passed per
        eval because it is fixed for the life of the fabric, and reading it from
        a Python float keeps the eval graph-capture safe.

        Args:
            timestep: integration step in seconds (positive).

        Raises:
            ValueError: if timestep is not positive.
        """
        if timestep <= 0:
            raise ValueError(f"timestep must be positive, got {timestep}")
        self._timestep = float(timestep)

    def _validate_speed_control_params(self):
        """Require the speed-control keys on a forcing attractor (fail loud).

        Raises:
            ValueError: if ``speed_control`` is absent, or is True while
                ``velocity_max`` / ``speed_scale`` (or, for ``grouped_l2``,
                ``speed_control_group_dim``) are missing, the declared
                ``speed_control_mode`` is unknown, or ``speed_scale`` is
                outside (0, 1].
        """
        if 'speed_control' not in self.params:
            raise ValueError(
                "forcing attractor params must declare a 'speed_control' bool")
        if not self.params['speed_control']:
            return
        for key in ('velocity_max', 'speed_scale'):
            if key not in self.params:
                raise ValueError(
                    f"forcing attractor has speed_control: True but is "
                    f"missing required '{key}'")
        speed_scale = self.params['speed_scale']
        if not 0. < speed_scale <= 1.:
            raise ValueError(
                f"speed_scale must be in (0, 1], got {speed_scale}")
        mode = (self.params['speed_control_mode']
                if 'speed_control_mode' in self.params else 'per_coordinate')
        if mode == 'per_coordinate':
            return
        if mode == 'grouped_l2':
            if 'speed_control_group_dim' not in self.params:
                raise ValueError(
                    "forcing attractor has speed_control_mode: grouped_l2 but "
                    "is missing required 'speed_control_group_dim'")
            return
        raise ValueError(
            f"unknown speed_control_mode {mode!r}; expected 'per_coordinate' "
            f"or 'grouped_l2'")

    def _build_speed_limit(self, dim, batch_size):
        """Materialize the base cap and the scale buffers, now that the
        attractor-space dimension and batch size are known.

        Called once on the first forcing force eval; the resulting buffers are
        fixed-address so the captured graph reads stable addresses and later
        in-place scale updates are visible to a replay. The base cap is the raw
        ``velocity_max``; the scales that derate it live in separate tensors so
        the effective cap can be recomputed exactly rather than mutated. For
        ``per_coordinate`` the cap acts per coordinate (scalar broadcasts, list
        must match ``dim``); for ``grouped_l2`` it acts on the L2 speed of each
        length-``group_dim`` group (scalar broadcasts, list must match the number
        of groups).

        Args:
            dim: attractor-space dimension (number of coordinates).
            batch_size: number of environments, sizing the per-env speed scale.

        Raises:
            ValueError: if a pending per-env speed_scale does not match
                ``batch_size``, a per-coordinate (or per-group) ``velocity_max``
                list does not match the space, any ``velocity_max`` is not
                positive, or a ``grouped_l2`` space is not divisible by
                ``group_dim``. ``conical_gain`` is not checked here: it is not
                part of the speed limit (a mis-sized list surfaces as a
                broadcast error in the force eval, built or not).
                Every check precedes every assignment, so a failed build
                leaves the term unbuilt and the next force eval retries it.
        """
        # Validate everything that can fail BEFORE any buffer is assigned: the
        # force eval rebuilds only while ``_velocity_max_base`` is None, so a
        # check that raised after the base cap was installed would leave the
        # term half-built (base set, scales None) and every later eval would
        # fail inside effective_velocity_max instead of rebuilding. A pending
        # per-env tensor's length is the one check that needs the batch size,
        # so it runs here, first; the velocity_max checks inside the two
        # builders already precede their own assignments.
        pending = self._pending_speed_scale
        if torch.is_tensor(pending) and pending.shape[0] != batch_size:
            raise ValueError(
                f"pending speed_scale has {pending.shape[0]} entries but "
                f"this attractor is batched over {batch_size} environments")

        if self._speed_control_mode == 'per_coordinate':
            self._build_per_coordinate_speed_limit(dim)
            scale_shape = (batch_size, 1)
            decimation_shape = (1, 1)
        elif self._speed_control_mode == 'grouped_l2':
            self._build_grouped_l2_speed_limit(dim)
            scale_shape = (batch_size, 1, 1)
            decimation_shape = (1, 1, 1)
        else:
            raise ValueError(
                f"unknown speed_control_mode {self._speed_control_mode!r}")

        # Per-env speed scale (domain randomization writes into this in place)
        # and the accumulated decimation scale, both broadcast against the base.
        # A per-env tensor requested before this point is applied now that the
        # batch size is known (its length was checked above).
        if torch.is_tensor(pending):
            self._speed_scale = pending.reshape(
                batch_size, *([1] * (len(scale_shape) - 1))).clone()
        else:
            self._speed_scale = torch.full(scale_shape, pending,
                                           dtype=torch.float32, device=self.device)
        self._decimation_scale = torch.full(decimation_shape,
                                            self._pending_decimation_scale,
                                            dtype=torch.float32, device=self.device)

    @property
    def effective_velocity_max(self):
        """The cap actually enforced: base * speed_scale * decimation.

        Shaped ``(B, dim)`` for ``per_coordinate`` and ``(B, num_groups, 1)`` for
        ``grouped_l2``. None until the buffers materialize on the first force eval.
        """
        if self._velocity_max_base is None:
            return None
        return self._velocity_max_base * self._speed_scale * self._decimation_scale

    def _build_per_coordinate_speed_limit(self, dim):
        """Materialize the per-coordinate base cap, shaped ``(1, dim)``."""
        velocity_max = self.params['velocity_max']
        if isinstance(velocity_max, (list, tuple)):
            if len(velocity_max) != dim:
                raise ValueError(
                    f"velocity_max has {len(velocity_max)} entries but this "
                    f"attractor space is {dim}-dimensional")
            velocity_max_vec = torch.tensor(velocity_max, dtype=torch.float32,
                                            device=self.device)
        else:
            velocity_max_vec = torch.full((dim,), float(velocity_max),
                                          dtype=torch.float32, device=self.device)
        if torch.any(velocity_max_vec <= 0.):
            raise ValueError("velocity_max entries must be positive")

        self._velocity_max_base = velocity_max_vec.unsqueeze(0)  # (1, dim)

    def _build_grouped_l2_speed_limit(self, dim):
        """Materialize the per-group base cap, shaped ``(1, num_groups, 1)`` so
        it broadcasts against reshaped ``(B, num_groups, group_dim)`` velocity."""
        group_dim = self._speed_control_group_dim
        if dim % group_dim != 0:
            raise ValueError(
                f"grouped_l2 speed control: attractor space dim {dim} is not "
                f"divisible by speed_control_group_dim {group_dim}")
        num_groups = dim // group_dim

        velocity_max = self.params['velocity_max']
        if isinstance(velocity_max, (list, tuple)):
            if len(velocity_max) != num_groups:
                raise ValueError(
                    f"velocity_max has {len(velocity_max)} entries but this "
                    f"attractor has {num_groups} groups of {group_dim}")
            velocity_max_vec = torch.tensor(velocity_max, dtype=torch.float32,
                                            device=self.device)
        else:
            velocity_max_vec = torch.full((num_groups,), float(velocity_max),
                                          dtype=torch.float32, device=self.device)
        if torch.any(velocity_max_vec <= 0.):
            raise ValueError("velocity_max entries must be positive")

        self._num_groups = num_groups
        self._velocity_max_base = velocity_max_vec.view(1, num_groups, 1)

    def rescale_velocity_max(self, factor):
        """Divide this attractor's velocity cap by ``factor``.

        Used to account for decimated integration: if the fabric velocity is
        transmitted to a downstream controller that effectively scales it by
        ``factor``, dividing the cap keeps the commanded velocity within the
        intended limit. Deliberately multiplicative — repeated calls compose, so
        a caller tracking its own running factor can move the cap to any value by
        passing the ratio. It scales only this attractor's own decimation state,
        never the shared ``params`` dict, so attractors built from one YAML block
        do not compound each other.

        No-op unless this attractor has speed control enabled. Safe before or
        after the first force eval: before, it accumulates into the pending
        scale; after, it updates the fixed-address tensor in place, so a captured
        graph picks the new cap up on its next replay.

        Args:
            factor: positive scale (typically the integration decimation).

        Raises:
            ValueError: if ``factor`` is not positive.
        """
        if factor <= 0:
            raise ValueError(f"rescale factor must be positive, got {factor}")
        if not self._speed_control:
            return
        if self._decimation_scale is None:
            self._pending_decimation_scale /= factor
        else:
            self._decimation_scale.div_(factor)

    @property
    def has_speed_control(self):
        """True if this attractor enforces a velocity cap."""
        return self._speed_control

    @property
    def speed_control_mode(self):
        """How the cap measures speed: ``'per_coordinate'`` or ``'grouped_l2'``.
        None when speed control is disabled. A caller checking the cap has to
        measure the same way the limit does."""
        return self._speed_control_mode

    def set_speed_scale(self, scale, validate=True):
        """Set the velocity-cap derating factor, replacing the current value.

        Unlike rescale_velocity_max() this is absolute, not multiplicative: a
        consumer that anneals or randomizes speed (e.g. an ADR schedule) owns the
        whole factor, so its schedule cannot silently compound with the YAML
        value it overrides. A float applies uniformly across the batch; a
        per-environment tensor of shape ``(B,)`` / ``(B, 1)`` randomizes the cap
        across it.

        Safe before or after the first force eval: before, the scale (float or
        tensor) is stored as the pending scale and applied when the buffers are
        built; after, the fixed-address tensor is written in place, so a
        captured graph picks the new cap up on its next replay. A pending
        tensor's length is checked against the batch at build time.

        The range check on a tensor is one fused reduction and therefore one
        device-to-host synchronization per attractor per call (it has to read
        the result back); it rejects NaN along with out-of-range entries. A
        caller that already bounds the values — a per-env sampler drawing from
        a fixed interval — can pass ``validate=False`` to skip it and keep a
        per-step push sync-free. Out of range values are then applied
        unchecked, so only skip it when the source guarantees the interval. A
        float is always checked (host-side, free). The shape check is free
        either way.

        Args:
            scale: float or tensor in (0, 1]; a tensor must be per-environment,
                shaped ``(B,)`` or ``(B, 1)``.
            validate: check every tensor entry lies in (0, 1] and is not NaN
                (default True).

        Raises:
            ValueError: if this attractor has no speed control, if any checked
                entry is outside (0, 1] or NaN, or if a tensor's shape is not
                one entry per environment (``(B,)`` / ``(B, 1)``), or its
                length does not match the built batch.
        """
        if not self._speed_control:
            raise ValueError(
                "cannot set a speed scale on an attractor with speed_control "
                "disabled; enable it in the fabric params first")
        if torch.is_tensor(scale):
            # One entry per environment: exactly (B,) or (B, 1). An explicit
            # rank/column check (not numel() == shape[0], which also lets a
            # (B, 1, 1) through) so a malformed sampler output raises the
            # documented ValueError here instead of being reshaped into place.
            if scale.dim() not in (1, 2) or (scale.dim() == 2 and scale.shape[1] != 1):
                raise ValueError(
                    f"a tensor speed_scale must be per-environment, shaped (B,) "
                    f"or (B, 1), got shape {tuple(scale.shape)}; pass a float "
                    f"to scale the whole batch")
            # One fused reduction, hence one device-to-host sync. Written as
            # "not inside (0, 1]" rather than "below or above" so a NaN entry,
            # for which both comparisons are False, is rejected too.
            if validate and bool(torch.any(~((scale > 0.) & (scale <= 1.)))):
                raise ValueError(
                    "speed_scale entries must be in (0, 1] (NaN is rejected)")
            if self._speed_scale is None:
                # Batch size unknown until the first force eval: keep a private
                # copy so the caller's buffer cannot alias the term's state, and
                # let _build_speed_limit size-check and place it.
                self._pending_speed_scale = scale.detach().reshape(
                    scale.shape[0]).to(device=self.device, dtype=torch.float32).clone()
                return
            scale_col = scale.reshape(scale.shape[0], *([1] * (self._speed_scale.dim() - 1)))
            if scale_col.shape[0] != self._speed_scale.shape[0]:
                raise ValueError(
                    f"speed_scale has {scale_col.shape[0]} entries but this "
                    f"attractor is batched over {self._speed_scale.shape[0]} "
                    f"environments")
            self._speed_scale.copy_(scale_col)
            return

        if not 0. < scale <= 1.:
            raise ValueError(f"speed_scale must be in (0, 1], got {scale}")
        if self._speed_scale is None:
            self._pending_speed_scale = float(scale)
        else:
            self._speed_scale.fill_(float(scale))

    def metric_eval(self, x, xd, features):
        """
        Evaluate the metric for this attractor term.
        -----------------------------
        @param x: position
        @param xd: velocity
        @param features: dictionary of features (inputs) to pass to this term.
        @return M: metric
        """
        # Check to see if no target is set. If true, then
        # set priority metric/mass to zeros as this will drop
        # out the effect of this fabric component entirely.

        if self.metric is None:
            self.metric = torch.zeros(x.shape[0], x.shape[1], x.shape[1], requires_grad=False,
                                      device=self.device)
            self.force = torch.zeros(x.shape[0], x.shape[1], requires_grad=False,
                                      device=self.device)
            self.ones_like_x = torch.ones_like(x)
        
        if self.graph_capturable:
            self.metric.zero_().detach_()
            self.force.zero_().detach_()
        else:
            self.metric = torch.zeros_like(self.metric)
            self.force = torch.zeros_like(self.force)

        if features is not None:
            self.position_error = x - features
            scaled_mass =\
                    (self.params['max_isotropic_mass'] - self.params['min_isotropic_mass']) *\
                    (.5 * torch.tanh(-self.params['mass_sharpness'] * \
                        (torch.linalg.norm(self.position_error, dim=1) -\
                         self.params['mass_switch_offset'])) + .5).unsqueeze(1) +\
                    self.params['min_isotropic_mass']
            metric_collapsed = scaled_mass * self.ones_like_x # torch.ones_like(x)
            if self.graph_capturable:
                self.metric.copy_(torch.diag_embed(metric_collapsed))
            else:
                self.metric = torch.diag_embed(metric_collapsed)

        if torch.is_tensor(self.params['toggle']):
            if self.graph_capturable:
                self.metric.copy_(self.params['toggle'].unsqueeze(2) * self.metric)
            else:
                self.metric = self.params['toggle'].unsqueeze(2) * self.metric
        else:
            if self.graph_capturable:
                self.metric.copy_(self.params['toggle'] * self.metric)
            else:
                self.metric = self.params['toggle'] * self.metric

    @property
    def _step(self):
        """The integration step, or a loud failure if nobody supplied one.

        Raises:
            ValueError: if the owning fabric never pushed down a timestep.
        """
        if self._timestep is None:
            raise ValueError(
                "speed control needs the integration timestep to size itself; "
                "the owning fabric sets it via set_timestep() when the term is "
                "added, so a bare Attractor must be told directly")
        return self._timestep

    def _project_within_cap(self, xdd, xd, velocity_max):
        """Clamp the commanded acceleration to whatever keeps the next step's
        speed inside the cap.

        ``xd + xdd*dt`` is the velocity this term is asking the integrator for;
        the cap says which velocities are admissible. Projecting that request
        back onto the admissible set and re-deriving the acceleration bounds the
        speed with no term opposing the drive, so nothing has to be stiff.

        What passes through untouched is a request that already lands inside the
        cap — *not* every state whose measured speed is inside it. Far from the
        target a saturated drive asks for conical_gain*dt of speed, which alone
        can exceed the cap, so the clamp binds continuously through a fast
        traverse. It goes inactive near the target, where the drive collapses and
        the request falls inside; that is the regime that fixes the steady-state
        error, so the conical spring sets it exactly as configured.

        Because the clamp is what sets the traverse speed, and the realized
        motion is a metric-weighted blend of every term's request, the achieved
        speed sits below the cap by an amount that shrinks as the step does.

        Acting before the step rather than reacting after it is what holds the
        cap however large the drive is. Any scheme that instead opposes an
        already-excessive speed can remove no more than the velocity present,
        which floors the reachable cap at conical_gain*dt — and the caps here go
        well below that once a speed scale is applied.

        Bounding this term's own request is not the same as bounding the robot:
        the leaf metric, the other terms and the cspace pullback all act between
        here and the integrator, so the realized speed only approximately
        respects the cap.

        Args:
            xdd: commanded attractor-space acceleration.
            xd: measured attractor-space velocity.
            velocity_max: effective cap, broadcast per coordinate or per group.

        Returns:
            The acceleration with the over-cap excess removed.
        """
        # Measured a full step ahead. Measuring the excess at the velocity
        # already reached instead removes it a step late, by which time an
        # unclamped drive has injected conical_gain*dt of speed: the settled
        # speed is then cap + (1 - lookahead)*drive*dt, so only a full step of
        # lookahead lands on the cap rather than above it.
        requested = xd + xdd * self._step
        if self._speed_control_mode == 'per_coordinate':
            admissible = torch.clamp(requested, -velocity_max, velocity_max)
        elif self._speed_control_mode == 'grouped_l2':
            grouped = requested.reshape(requested.shape[0], self._num_groups, -1)
            speed = torch.linalg.norm(grouped, dim=2, keepdim=True)
            # Shrink only the groups that overshoot; direction is preserved, so
            # the cap binds the speed without steering the motion.
            shrink = torch.clamp(velocity_max / speed.clamp_min(1e-9), max=1.)
            admissible = (grouped * shrink).reshape(requested.shape)
        else:
            raise ValueError(
                f"unknown speed_control_mode {self._speed_control_mode!r}")
        # Subtract the trimmed-off excess rather than re-deriving the
        # acceleration from `admissible`. The two agree in exact arithmetic, but
        # recovering xdd as (admissible - xd)/dt cancels xd against itself and
        # loses precision when xdd*dt is small next to xd. This form returns xdd
        # bit-for-bit whenever the cap is not binding.
        return xdd - (requested - admissible) / self._step

    def force_eval(self, x, xd, features):
        """
        Evaluate the force for this attractor term.
        -----------------------------
        @param x: position
        @param xd: velocity
        @param features: features (inputs) to pass to this term.
        @return force: batch bxn tensor of policy forces
        """
        # The one-shot damping position (auto-aligned to the target below, or staged by a caller) is consumed by this evaluation
        # whether it succeeds (reset at the end of the body) or fails anywhere (reset here).
        try:
            self._force_eval_body(x, xd, features)
        except BaseException:
            self._damping_position = None
            raise

    def _force_eval_body(self, x, xd, features):
        # Check to see if no target is set. If true, then
        # set acceleration to zeros.
        #xdd = None
        if features is None:
            xdd = torch.zeros(x.shape, device=self.device)
        else:
            if x.shape != features.shape:
                raise ValueError('Dimensionality mismatch between position and position target in \
                       attractor.')

            position_error = x - features
            error_norm = torch.linalg.norm(position_error, dim=1).unsqueeze(1)
            scaling = self.params['conical_gain'] * torch.tanh(
                self.params['conical_sharpness'] * error_norm)

            xdd_not_hd2 = -scaling * torch.nn.functional.normalize(position_error)

            # If not forcing policy, convert into geometry.
            if not self.is_forcing_policy:
                vel_squared = torch.sum(xd*xd, dim=1).unsqueeze(1)
                xdd = vel_squared * xdd_not_hd2
            else:
                # Default sets damping position equal to pose target.
                if self._damping_position is None:
                    self._damping_position = features
            
                # If position shape doesn't align with target shape, then throw error.
                if x.shape != self._damping_position.shape:
                    print('pos shape', x.shape)
                    print('damping shape', self._damping_position.shape)
                    raise ValueError('Dimensionality mismatch between position and damping target in \
                           attractor.')

                # Add on damping when sufficiently close to damping position.
                damping_position_error = x - self._damping_position
                damping = (.5 * torch.tanh(-self.params['damping_sharpness'] * \
                        (torch.linalg.norm(damping_position_error, dim=1) -\
                         self.params['damping_radius'])).unsqueeze(1) + .5)
                damping = self.params['damping'] * damping

                xdd = xdd_not_hd2 - damping * xd

                # Velocity limit. The cap is recomputed from the immutable base
                # each eval so the scales can be updated without accumulating
                # drift.
                if self._speed_control:
                    if self._velocity_max_base is None:
                        self._build_speed_limit(x.shape[1], x.shape[0])
                    velocity_max = self.effective_velocity_max
                    xdd = self._project_within_cap(xdd, xd, velocity_max)

        # Convert to force.
        if self.graph_capturable:
            self.force.copy_(-torch.bmm(self.metric, xdd.unsqueeze(2)).squeeze(2))
        else:
            self.force = -torch.bmm(self.metric, xdd.unsqueeze(2)).squeeze(2)

        # Finally, reset damping position to None to force that
        # by default: the damping position will be aligned with the position target the next cycle
        # NOTE: damping position can also be set externally and placed at a different location
        # from the target position via the setter damping position attribute below.
        self._damping_position = None

    @property
    def damping_position(self):
        return self._damping_position

    @damping_position.setter
    def damping_position(self, damping_position):
        self._damping_position = damping_position
