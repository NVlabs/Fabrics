# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.                          
                                                                                                     
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Implements a map to a 3D point on the robot body.
"""

import os
from contextvars import ContextVar
from typing import NamedTuple
from weakref import finalize

import torch
import warp as wp

from fabrics_sim.prod.curvature import RobotCurvature
from fabrics_sim.prod.kinematics import Kinematics
from fabrics_sim.taskmaps.maps_base import BaseMap
from fabrics_sim.utils.warp_compat import WP_JOINT_REVOLUTE, borrow_warp_output_grad, ensure_warp_torch

ensure_warp_torch()

def _quat_xyzw_to_R(q):
    """Pure-torch quaternion (xyzw) -> 3x3 rotation matrix, batched.
    Autograd-friendly (no warp custom ops in this path)."""
    x, y, z, w = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = torch.stack([
        torch.stack([1 - 2 * (yy + zz), 2 * (xy - wz),     2 * (xz + wy)], dim=-1),
        torch.stack([2 * (xy + wz),     1 - 2 * (xx + zz), 2 * (yz - wx)], dim=-1),
        torch.stack([2 * (xz - wy),     2 * (yz + wx),     1 - 2 * (xx + yy)], dim=-1),
    ], dim=-2)
    return R


class RobotKinematics(torch.autograd.Function):
    """Differentiate FK while owning mutable buffers for the autograd lifetime."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        joint_q: torch.Tensor,
        robot_kinematics: Kinematics,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        ctx.robot_kinematics = robot_kinematics
        ctx.joint_q = wp.torch.from_torch(joint_q, requires_grad=False)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(joint_q)
            ctx.fk_tape = wp.Tape()
            ctx.jacobian_tape = wp.Tape()
            with ctx.fk_tape:
                robot_kinematics.eval(ctx.joint_q)
            with ctx.jacobian_tape:
                robot_kinematics.eval_jacobians()
        else:
            robot_kinematics.eval(ctx.joint_q, jacobians=True)
        # Fresh views keep autograd metadata out of the cached workspace handles.
        return (
            robot_kinematics.batch_link_transforms_torch.detach(),
            robot_kinematics.batch_link_jacobians_torch.detach(),
        )

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        adj_link_transforms: torch.Tensor | None,
        adj_jacobians: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None]:
        kin = ctx.robot_kinematics
        # A fresh result prevents retained backward calls from overwriting
        # gradients already returned to Torch, without an extra clone.
        gradient = torch.zeros_like(ctx.saved_tensors[0])
        ctx.joint_q.grad = wp.torch.from_torch(gradient, requires_grad=False)
        if adj_link_transforms is None:
            kin.batch_link_transforms.grad.zero_()
        else:
            kin.batch_link_transforms.grad.assign(
                wp.torch.from_torch(
                    adj_link_transforms.detach().contiguous(),
                    dtype=wp.transform,
                    requires_grad=False,
                )
            )
        if adj_jacobians is not None:
            # Jacobian adjoints are read-only; transform/axis adjoints accumulate.
            borrow_warp_output_grad(kin.batch_link_jacobians, adj_jacobians)
            kin.batch_joint_axes.grad.zero_()
            ctx.jacobian_tape.backward()
        ctx.fk_tape.backward()
        return (gradient, None)


_ExpansionSignature = tuple[bool, tuple[str, ...], tuple[tuple[str, str, float, float], ...]]
_PoolKey = tuple[int, _ExpansionSignature]
_GradStreamKey = tuple[int, int] | None


class _KinematicsEntry(NamedTuple):
    q: torch.Tensor
    version: int
    kinematics: Kinematics
    transforms: torch.Tensor
    jacobians: torch.Tensor
    capturing: bool


class _KinematicsPool:
    """LRU pool shared by compatible taskmaps within one fabric.

    Taskmaps over the same robot evaluated at the same q tensor share one FK
    eval. Each live q keeps its OWN instance (results live in that instance's
    warp buffers), so a later eval at a different q can't overwrite a cached
    result. Entries hold a strong ref to q — its storage can't be recycled
    into a new tensor while the entry lives.

    Differentiable calls own independent workspaces for their autograd graph's
    lifetime. Completed eager workspaces can be reused on the same streams;
    CUDA captures always allocate private storage in Torch's graph pool.

    Staleness is guarded at four levels:
    - cache HITS are only served while a fabric step is in progress (the
      window BaseFabric.eval_natural brackets); any call outside it — e.g.
      an adapter querying taskspace state between steps — computes fresh.
      This makes the pool immune to q writes the version counter can't see
      (raw warp kernels): all the pool's benefit is sharing WITHIN one step,
      and q cannot be externally rewritten mid-step;
    - q's in-place version counter invalidates on any write through torch;
    - entries are scoped to their CUDA-graph capture state (see eval);
    - entries live at most one step (released when eval_natural finishes).
    """

    SIZE = 3  # q, q_eps, plus one spare for a detached alias of q

    def __init__(
        self,
        urdf_path: str,
        batch_size: int,
        device: str,
        usd_variants: dict[str, str] | None = None,
    ) -> None:
        self.urdf_path = urdf_path
        self.batch_size = batch_size
        self.device = device
        self.usd_variants = None if usd_variants is None else dict(usd_variants)
        # Metadata instance (URDF parse, link indices, joint info); also serves
        # as the first eval slot.
        self.meta = Kinematics(
            urdf_path, batch_size, False, device=device, usd_variants=self.usd_variants
        )
        self._free = [self.meta]
        self._num_built = 1
        self._entries: dict[_PoolKey, _KinematicsEntry] = {}
        self._order: list[_PoolKey] = []
        self._grad_free: list[tuple[_GradStreamKey, Kinematics]] = []

    def _release_grad(self, stream: _GradStreamKey, kin: Kinematics) -> None:
        kin.batch_link_jacobians.grad = None
        if len(self._grad_free) < self.SIZE:
            self._grad_free.append((stream, kin))

    def _acquire_grad(self, stream: _GradStreamKey) -> Kinematics:
        for index, (candidate_stream, kin) in enumerate(self._grad_free):
            if candidate_stream == stream:
                self._grad_free.pop(index)
                return kin
        return self.meta.create_workspace()

    def _evict(self, key: _PoolKey) -> Kinematics:
        entry = self._entries.pop(key)
        self._order.remove(key)
        return entry.kinematics

    def _acquire(self) -> Kinematics:
        if self._free:
            return self._free.pop()
        if self._num_built < self.SIZE:
            kin = Kinematics(
                self.urdf_path, self.batch_size, False,
                device=self.device, usd_variants=self.usd_variants,
            )
            self._num_built += 1
            return kin
        return self._evict(self._order[0])

    def release_entries(self) -> None:
        """Drop every cached result; Kinematics instances stay for reuse."""
        for entry in self._entries.values():
            self._free.append(entry.kinematics)
        self._entries.clear()
        self._order.clear()

    def eval(
        self, q: torch.Tensor, q_kin: torch.Tensor, expand_sig: _ExpansionSignature
    ) -> tuple[torch.Tensor, torch.Tensor, Kinematics]:
        """FK at q_kin, memoized on the ROOT q tensor (identity + version).
        expand_sig discriminates taskmaps whose q -> q_kin expansion differs.
        Returns (link_transforms, jacobians, kin_instance).

        FABRICS_SIM_DISABLE_FK_POOL=1 forces a fresh FK per call for debugging.
        """
        if torch.is_grad_enabled() and q_kin.requires_grad:
            # The Warp tape retains aliases of the complete FK workspace.
            # Retained graphs keep their workspace alive via the tape, so only
            # workspaces from released eager contexts can be reused.
            capturing = q.is_cuda and torch.cuda.is_current_stream_capturing()
            stream = None
            if q.is_cuda:
                stream = (
                    torch.cuda.current_stream(q.device).cuda_stream,
                    wp.get_stream(self.device).cuda_stream,
                )
            if capturing:
                kin = self.meta.create_workspace(initialize=False)
            else:
                kin = self._acquire_grad(stream)
            transforms, jacobians = RobotKinematics.apply(q_kin, kin)
            if not capturing:
                # Gathered taskmap outputs own their data. The underlying
                # workspace can be reused only after its autograd context dies,
                # on the same streams. Captures always own separate storage.
                finalize(transforms.grad_fn, self._release_grad, stream, kin)
            return transforms, jacobians, kin
        # Inference tensors have no version counter, so mutations cannot
        # invalidate a cached result. Evaluate them fresh even within a step.
        steps = _fk_steps.get()
        if not steps or q.is_inference() or os.environ.get("FABRICS_SIM_DISABLE_FK_POOL") == "1":
            kin = self._acquire()
            try:
                transforms, jacobians = RobotKinematics.apply(q_kin, kin)
            finally:
                self._free.append(kin)
            return transforms, jacobians, kin
        steps[-1].add(self)
        # Entries are only valid within the capture state they were created
        # in. An entry from the eager warmup would otherwise HIT during CUDA
        # graph capture (q's version is unchanged) and the FK launch would be
        # omitted from the recorded graph — replays would then read
        # warmup-frozen kinematics forever. The reverse (capture-era entry
        # serving a later eager call) is equally stale.
        capturing = q.is_cuda and torch.cuda.is_current_stream_capturing()
        key = (id(q), expand_sig)
        entry = self._entries.get(key)
        if entry is not None:
            if entry.q is q and entry.version == q._version and entry.capturing == capturing:
                self._order.remove(key)
                self._order.append(key)
                return entry.transforms, entry.jacobians, entry.kinematics
            kin = self._evict(key)  # same tensor mutated in place: reuse slot
        else:
            kin = self._acquire()
        try:
            transforms, jacobians = RobotKinematics.apply(q_kin, kin)
        except BaseException:
            # A failed launch must not permanently consume a pool slot.
            self._free.append(kin)
            raise
        self._entries[key] = _KinematicsEntry(q, q._version, kin, transforms, jacobians, capturing)
        self._order.append(key)
        return transforms, jacobians, kin


_fk_steps: ContextVar[tuple[set[_KinematicsPool], ...]] = ContextVar("fk_steps", default=())


def begin_fk_pool_step() -> None:
    """Open the window in which FK cache hits may be served. Called by
    BaseFabric.eval_natural on entry."""
    _fk_steps.set((*_fk_steps.get(), set()))


def end_fk_pool_step() -> None:
    """Close the hit window and drop all cached FK results, so no entry
    outlives one fabric step. Called by BaseFabric.eval_natural on exit."""
    steps = _fk_steps.get()
    _fk_steps.set(steps[:-1])
    for pool in steps[-1]:
        pool.release_entries()


class RobotFrameOriginsTaskMap(BaseMap):
    def __init__(
        self,
        urdf_path,
        link_names,
        batch_size,
        device,
        fabric_cspace_names=None,
        mimic_info=None,
        reference_frame_name=None,
        usd_variants=None,
    ):
        """
        Constructor for building the desired robot taskmap.
        -----------------------------------------
        :param urdf_path: str, robot URDF filepath
        :param link_names: list of link names (str) of the robot to build the taskmap
        :param batch_size: int, size of the batch of robots
        :param device: type str that sets the cuda device for the fabric
        :param fabric_cspace_names: optional list of joint names in the fabric's ordering.
               If the internal Kinematics parser produces a different joint ordering,
               a reorder map is built so incoming q gets remapped before FK.
        :param mimic_info: optional dict from fabric._mimic_info. When present and
               has_mimics=True, the taskmap builds an expand-matrix that:
               (a) reorders the fabric's INDEPENDENT-DOF q into the kinematics'
                   FULL-DOF q ordering, and
               (b) fills in mimic-joint slots as ``multiplier * master_q + offset``.
               After FK, the Jacobian is then compressed by the same matrix (its
               transpose pulls mimic contributions back onto their master columns).
               When no mimics exist, this collapses to the plain reorder behavior
               from fabric_cspace_names.
        :param reference_frame_name: optional URDF link name. When provided,
               positions and the Jacobian are returned in that link's frame
               (rather than world). The Jacobian columns for any joints
               upstream of the reference frame collapse to zero by the chain
               rule, so the attractor automatically decouples from those
               joints (e.g. mobile-base DOFs).
        """
        super().__init__(device)

        # Allocate for robot kinemtics, the relevant link indices, and the batch size.
        self.urdf_path = urdf_path
        self.usd_variants = usd_variants
        self.robot_kinematics = None
        self.link_names = link_names
        self.link_indices = None
        self.batch_size = batch_size
        self._fabric_cspace_names = fabric_cspace_names
        self._mimic_info = mimic_info
        self._reference_frame_name = reference_frame_name
        self._reference_frame_idx = None
        self._mask_omega = None

        self.init_robot_kinematics(self.batch_size)

    def init_robot_kinematics(self, batch_size):
        # Start with an independent pool. BaseFabric shares compatible maps
        # when registering them, without aliasing another fabric's graph buffers.
        self._pool = _KinematicsPool(
            self.urdf_path, batch_size, self.device, self.usd_variants
        )
        self.robot_kinematics = self._pool.meta

        self.link_indices =  []
        for link_name in self.link_names:
            self.link_indices.append(self.robot_kinematics.get_link_index(link_name))
        self.link_indices = torch.tensor(self.link_indices, device=self.device)

        self.batch_size = batch_size

        # Build reorder map if the fabric's cspace ordering differs from the
        # internal Kinematics parser's ordering.
        self._q_reorder = None
        self._q_inv_reorder = None
        # Mimic-expansion path replaces the plain reorder when the URDF has
        # <mimic> joints; the matrix it builds encodes BOTH the reorder AND
        # the multiplier-fill-in for mimic slots.
        self._expand_matrix = None
        self._expand_offset = None
        self._has_mimics = bool(self._mimic_info and self._mimic_info.get("has_mimics"))
        mimic_signature = ()

        if self._has_mimics and self._fabric_cspace_names is not None:
            kin_names = list(self.robot_kinematics.urdf_info.cspace_names)
            indep_names = list(self._fabric_cspace_names)
            indep_name_to_fabric_idx = {n: i for i, n in enumerate(indep_names)}
            mimics_raw = self._mimic_info.get("mimics_raw", {})
            # Callers may override the URDF's mimic multipliers or offsets.
            mimic_signature = tuple(
                (name, info["master"], float(info["multiplier"]), float(info["offset"]))
                for name, info in sorted(mimics_raw.items())
            )

            num_full = len(kin_names)
            num_indep = len(indep_names)
            T = torch.zeros((num_full, num_indep), dtype=torch.float32, device=self.device)
            b = torch.zeros((num_full,), dtype=torch.float32, device=self.device)
            for kin_idx, jname in enumerate(kin_names):
                if jname in mimics_raw:
                    info = mimics_raw[jname]
                    master_name = info["master"]
                    if master_name not in indep_name_to_fabric_idx:
                        raise RuntimeError(
                            f"mimic {jname} references unknown master {master_name}; "
                            f"fabric's independent set: {indep_names}")
                    T[kin_idx, indep_name_to_fabric_idx[master_name]] = info["multiplier"]
                    b[kin_idx] = info["offset"]
                else:
                    if jname not in indep_name_to_fabric_idx:
                        raise RuntimeError(
                            f"non-mimic kinematics joint {jname} missing from fabric's "
                            f"independent set: {indep_names}")
                    T[kin_idx, indep_name_to_fabric_idx[jname]] = 1.0
            self._expand_matrix = T
            self._expand_offset = b
        elif self._fabric_cspace_names is not None:
            kin_names = self.robot_kinematics.urdf_info.cspace_names
            if list(self._fabric_cspace_names) != list(kin_names):
                # Build map: for each kinematics cspace index, which fabric cspace index?
                fabric_name_to_idx = {n: i for i, n in enumerate(self._fabric_cspace_names)}
                reorder = [fabric_name_to_idx[n] for n in kin_names]
                self._q_reorder = torch.tensor(reorder, device=self.device, dtype=torch.long)
                self._q_inv_reorder = torch.argsort(self._q_reorder)

        # Discriminates taskmaps whose q -> q_kin expansion differs, so the FK
        # pool never serves one map's eval to a map that expands q differently.
        self._expand_sig = (bool(self._has_mimics),
                            tuple(self._fabric_cspace_names or ()), mimic_signature)

        # Reference-frame bookkeeping: look up the ref link and precompute the
        # (cspace_dim,) mask of "joints whose rotation rotates the ref frame".
        # Revolute joint k (in kinematics order) rotates the ref frame iff its
        # child link is the ref link itself OR an ancestor of the ref link.
        # Prismatic joints contribute zero angular term to any link's R.
        if self._reference_frame_name is not None:
            self._reference_frame_idx = self.robot_kinematics.get_link_index(
                self._reference_frame_name)
            cspace2link = self.robot_kinematics.cspace2link.numpy()
            joint_types = self.robot_kinematics.joint_types.numpy()
            ancestry = self.robot_kinematics.link_ancestory_matrix.numpy()
            cspace_dim = len(cspace2link)
            mask_np = []
            for k in range(cspace_dim):
                joint_link = int(cspace2link[k])
                jt = int(joint_types[joint_link])
                is_revolute = (jt == int(WP_JOINT_REVOLUTE))
                is_upstream = (joint_link == self._reference_frame_idx) or \
                    (int(ancestry[joint_link, self._reference_frame_idx]) == 1)
                mask_np.append(1.0 if (is_revolute and is_upstream) else 0.0)
            self._mask_omega = torch.tensor(
                mask_np, dtype=torch.float32, device=self.device)

    def share_kinematics_with(self, other: "RobotFrameOriginsTaskMap") -> bool:
        """Share FK storage with a compatible map owned by the same fabric."""
        if (self.urdf_path, self.batch_size, str(self.device)) != (
                other.urdf_path, other.batch_size, str(other.device)):
            return False
        if self._pool.usd_variants != other._pool.usd_variants:
            return False
        self._pool = other._pool
        self.robot_kinematics = other.robot_kinematics
        return True

    def forward_position(self, q, features):
        # Three ways the fabric's q (independent DOFs in fabric order) can
        # become the kinematics' q (full DOFs in kinematics order):
        #
        # 1. Mimic-bearing URDF -> use the expand-matrix path. q_kin = q @ T^T + b,
        #    and after FK the Jacobian is right-multiplied by T to sum mimic
        #    contributions back onto their master columns.
        # 2. Plain reorder (no mimics, same DOF count but different naming
        #    order) -> use _q_reorder / _q_inv_reorder, untouched from before.
        # 3. Identical fabric/kin ordering (no mimics, no reorder) -> pass q through.
        q_in_fabric = q
        if self._has_mimics:
            q_kin = q @ self._expand_matrix.t() + self._expand_offset
        elif self._q_reorder is not None:
            q_kin = q[:, self._q_reorder]
        else:
            q_kin = q

        link_transforms, jacobians, kin = self._pool.eval(q, q_kin, self._expand_sig)

        kin_cspace_dim = q_kin.shape[1]
        n_targets = self.link_indices.shape[0]

        if self._reference_frame_idx is None:
            # World-frame path (legacy).
            x = link_transforms[:, self.link_indices, :3].reshape(
                (self.batch_size, n_targets * 3))
            # jacobian is of shape (batch_size, num_links, root_dim, 3)
            # so we transpose the last two dimensions to get a
            # jacobian of shape (batch_size, num_links, 3, root_dim)
            # and then reshape it to (batch_size, num_links * 3, root_dim)
            jacobian = jacobians[:, self.link_indices, :, :].transpose(2, 3).reshape(
                self.batch_size, n_targets * 3, kin_cspace_dim)
        else:
            # Reference-frame path. Express target positions and the Jacobian
            # in the link `self._reference_frame_idx`'s body frame so that
            # joints upstream of (or at) the reference frame contribute zero
            # by the chain rule.
            t_world_targets = link_transforms[:, self.link_indices, :3]   # (B, N, 3)
            J_world_targets = jacobians[:, self.link_indices, :, :]        # (B, N, K, 3)
            t_ref = link_transforms[:, self._reference_frame_idx, :3]      # (B, 3)
            q_ref = link_transforms[:, self._reference_frame_idx, 3:7]     # (B, 4) xyzw
            J_ref = jacobians[:, self._reference_frame_idx, :, :]          # (B, K, 3)

            R_ref = _quat_xyzw_to_R(q_ref)                                 # (B, 3, 3)

            # Per-joint angular contribution to ref-link rotation. batch_joint_axes
            # holds each joint's axis expressed in world frame; read from the
            # pool instance that actually ran this q's FK.
            batch_joint_axes = kin.batch_joint_axes_torch.detach()
            omega_eff = batch_joint_axes * self._mask_omega.view(1, -1, 1)  # (B, K, 3)

            delta = t_world_targets - t_ref.unsqueeze(1)                   # (B, N, 3)
            J_diff = J_world_targets - J_ref.unsqueeze(1)                  # (B, N, K, 3)

            # cross_term[b, n, k, :] = delta[b, n, :] x omega_eff[b, k, :]
            cross_term = torch.cross(
                delta.unsqueeze(2).expand(-1, -1, kin_cspace_dim, -1),
                omega_eff.unsqueeze(1).expand(-1, n_targets, -1, -1),
                dim=-1)                                                    # (B, N, K, 3)
            J_world_total = J_diff + cross_term                            # (B, N, K, 3)

            # Apply R_ref^T to rotate world-frame results into ref-frame:
            # rows @ R applies R^T per row. Positions and Jacobian rows are
            # stacked and rotated with multiply+reduce — a K=3 batched GEMM is
            # a pathological cuBLAS shape (~4x slower than these two kernels).
            stacked = torch.cat(
                (delta,
                 J_world_total.reshape(self.batch_size, n_targets * kin_cspace_dim, 3)),
                dim=1)
            rotated = (stacked.unsqueeze(-1) * R_ref.unsqueeze(1)).sum(-2)
            x_unflat = rotated[:, :n_targets, :]                           # (B, N, 3)
            J_unflat = rotated[:, n_targets:, :].reshape(
                self.batch_size, n_targets, kin_cspace_dim, 3)             # (B, N, K, 3)

            x = x_unflat.reshape(self.batch_size, n_targets * 3)
            jacobian = J_unflat.transpose(2, 3).reshape(
                self.batch_size, n_targets * 3, kin_cspace_dim)

        if self._has_mimics:
            # Compress: J_fabric = J_kin @ T. Mimic-joint contributions accumulate
            # onto their master's independent column with multiplier weighting.
            jacobian = jacobian @ self._expand_matrix
        elif self._q_inv_reorder is not None:
            jacobian = jacobian[:, :, self._q_inv_reorder]

        return (x, jacobian)

    def forward_kinematics(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        features: torch.Tensor | None,
        q_eps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate point curvature directly, avoiding cancellation in differences of Jacobians."""
        x, jac = self(q, features)
        if self._has_mimics:
            q_kin = q @ self._expand_matrix.t() + self._expand_offset
            qd_kin = qd @ self._expand_matrix.t()
        elif self._q_reorder is not None:
            q_kin = q[:, self._q_reorder]
            qd_kin = qd[:, self._q_reorder]
        else:
            q_kin, qd_kin = q, qd
        reference = -1 if self._reference_frame_idx is None else self._reference_frame_idx
        curvature = RobotCurvature.apply(
            q_kin, qd_kin, self.link_indices, reference, self.robot_kinematics
        )
        return x, jac, curvature

    def get_reference_frame_world_transform(self, q):
        """Return ``(R, t)`` — the reference link's world-frame rotation
        matrix (B, 3, 3) and translation (B, 3) at the given q. Requires
        the taskmap to have been constructed with ``reference_frame_name``
        set."""
        assert self._reference_frame_idx is not None, (
            "get_reference_frame_world_transform: this taskmap was "
            "constructed without a reference frame; pass "
            "reference_frame_name=... at construction.")
        # Apply the same q-reorder / mimic-expand path used by forward_position
        # so the kinematics call gets q in its own ordering.
        if self._has_mimics:
            q_kin = q @ self._expand_matrix.t() + self._expand_offset
        elif self._q_reorder is not None:
            q_kin = q[:, self._q_reorder]
        else:
            q_kin = q
        link_transforms, _, _ = self._pool.eval(q, q_kin, self._expand_sig)
        t_ref = link_transforms[:, self._reference_frame_idx, :3].clone()
        q_ref = link_transforms[:, self._reference_frame_idx, 3:7]
        R_ref = _quat_xyzw_to_R(q_ref)
        return R_ref, t_ref
