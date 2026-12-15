"""Sim-side analytical gravity compensation for the physics example.

Computes per-joint gravity FF torque using a fresh Kinematics instance
(separate from the fabric — the fabric is *not* modified). The output
is in fabric joint ordering and is intended to be fed through
``IsaacLabRobotRuntime.step(..., extra_joint_effort=...)`` so the
implicit drive PD doesn't have to fight gravity.

Why this exists
---------------
Isaac Lab's built-in `get_gravity_compensation_forces` returns values
that don't match per-joint gravity loading on this rig (e.g.
+469 N·m on the knee where the PD steady-state back-solve implies
~25 N·m). The numbers are unreliable as a direct FF source. Computing
gravity FF analytically from the selected USD's kinematics and MassAPI
inertials matches the empirical PD back-solve to within ~10%.

Formula (per revolute joint k with world axis n_k):
    tau_g[k] = sum_{i downstream of k} m_i * (g × n_k) · (r_com_i - r_pivot_k)
where:
    g = gravity vector in world (defaults to [0, 0, -9.81])
    r_com_i = world position of link i's center of mass
    r_pivot_k = world position of the USD joint frame, including its child offset
This returns the gravity LOAD on each joint; compensation is its
negation, applied at the call site.

Floating-base note: this skips the 3 base joints (omni_x/y/yaw) — the
chassis is supported by the wheel-friction wrench PD, not by joint
torques.
"""

import re

import torch
import warp as wp

from fabrics_sim.prod.kinematics import Kinematics


def build_revolute_upstream_mask(cspace2link, joint_types, ancestry, num_links,
                                  revolute_int, device):
    """Precompute the (L, n) mask:
        mask[i, k] = 1 if joint k is revolute AND cspace2link[k] is upstream-of or
                    equal-to link i; else 0.

    Inputs accepted as torch tensors of dtype long (on `device`):
      cspace2link : (n,)  — link index of each cspace joint
      joint_types : (L,)  — int code per link's parent joint
      ancestry    : (L, L) — ancestry[i, j] = 1 iff link i is a strict ancestor of link j
    Returns a float32 (L, n) tensor. Configuration-independent — call once at construction.
    """
    L = num_links

    joint_link = cspace2link.long()                              # (n,)
    is_revolute = (joint_types[joint_link] == revolute_int).float()  # (n,)

    # self_mask[l, k] = 1 if l == joint_link[k]
    self_mask = (torch.arange(L, device=device).unsqueeze(1) == joint_link.unsqueeze(0)).float()
    # desc_mask[l, k] = 1 if joint_link[k] is a strict ancestor of l, i.e. ancestry[joint_link[k], l] == 1
    desc_mask = ancestry[joint_link, :].t().float()              # (L, n)

    mask = ((self_mask + desc_mask).clamp_max_(1.0)) * is_revolute.unsqueeze(0)
    return mask


def _revolute_int():
    """Match the joint-type integer used by Newton / warp.sim."""
    try:
        import newton
        return int(newton.JOINT_REVOLUTE)
    except Exception:
        return 1  # WP_JOINT_REVOLUTE


def _quat_xyzw_to_R(q):
    """(..., 4) xyzw → (..., 3, 3) rotation matrix."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R00 = 1 - 2 * (y * y + z * z)
    R01 = 2 * (x * y - z * w)
    R02 = 2 * (x * z + y * w)
    R10 = 2 * (x * y + z * w)
    R11 = 1 - 2 * (x * x + z * z)
    R12 = 2 * (y * z - x * w)
    R20 = 2 * (x * z - y * w)
    R21 = 2 * (y * z + x * w)
    R22 = 1 - 2 * (x * x + y * y)
    return torch.stack([
        torch.stack([R00, R01, R02], dim=-1),
        torch.stack([R10, R11, R12], dim=-1),
        torch.stack([R20, R21, R22], dim=-1),
    ], dim=-2)


@wp.kernel
def _gravity_compensation_kernel(
    link_transforms: wp.array(dtype=wp.transform, ndim=2),
    joint_axes: wp.array(dtype=wp.vec3, ndim=2),
    cspace2link: wp.array(dtype=int),
    joint_frames_in_child: wp.array(dtype=wp.transform),
    body_mass: wp.array(dtype=float),
    body_com_local: wp.array(dtype=wp.vec3),
    downstream_mask: wp.array(dtype=float, ndim=2),
    gravity: wp.array(dtype=wp.vec3),
    num_links: int,
    tau_comp_kin: wp.array(dtype=float, ndim=2),
):
    """Compute analytical gravity compensation over (batch, joint)."""
    batch_index, joint_index = wp.tid()

    child_link = cspace2link[joint_index]
    pivot = wp.transform_get_translation(
        link_transforms[batch_index, child_link] * joint_frames_in_child[child_link])
    axis = joint_axes[batch_index, joint_index]
    gravity_cross_axis = wp.cross(gravity[batch_index], axis)

    tau_load = float(0.0)
    for link_index in range(num_links):
        weighted_mass = body_mass[link_index] * downstream_mask[
            link_index, joint_index]
        # Most links are outside this joint's subtree. Avoid transforming
        # their centers of mass while preserving the contributing sum order.
        if weighted_mass != 0.0:
            com_world = wp.transform_point(
                link_transforms[batch_index, link_index],
                body_com_local[link_index])
            tau_load += weighted_mass * wp.dot(
                gravity_cross_axis, com_world - pivot)

    tau_comp_kin[batch_index, joint_index] = -tau_load


def _list_link_names(kin, num_links):
    """Pull link names off the Kinematics instance with version tolerance."""
    for path in (("urdf_info", "link_names"),
                 ("urdf_info", "body_names"),
                 ("link_names",)):
        obj = kin
        ok = True
        for a in path:
            if hasattr(obj, a):
                obj = getattr(obj, a)
            else:
                ok = False
                break
        if ok:
            return list(obj)
    if hasattr(kin.model, "body_key"):
        return [kin.model.body_key[i] for i in range(num_links)]
    if hasattr(kin.model, "body_name"):
        return list(kin.model.body_name)
    raise RuntimeError("Couldn't locate link-names list on Kinematics")


class GravityCompensator:
    """Analytical gravity feedforward, computed from the inertials authored
    in the selected USD's MassAPI.

    Owns its own ``Kinematics`` instance so it does NOT depend on (or
    modify) the fabric's internal state. Output is (B, num_fabric_joints)
    in fabric joint ordering, with base-joint slots set to zero.

    Usage:
        gc = GravityCompensator(
            kinematics_usd_path=physics_usd_path,
            num_fabric_joints=fabric.num_joints,
            fabric_joint_names=fabric.get_joint_names(),
            base_joint_indices=base_joint_indices,
            batch_size=batch_size, device=device)   # inertials read from USD
        ...
        in loop:
            tau_ff = gc.compute(q)        # (B, num_fabric_joints)
            sim.step(q, qd, base_vel, extra_joint_effort=tau_ff)
    """

    def __init__(self, kinematics_usd_path, num_fabric_joints,
                 fabric_joint_names,
                 base_joint_indices=(),
                 mimic_info=None, gravity=(0.0, 0.0, -9.81),
                 compensated_joint_regex=None,
                 base_fixture_variant=None,
                 batch_size=1, device="cuda:0",
                 thread_across_links=True,
                 use_warp_kernel=True, usd_variants: dict[str, str] | None = None):
        if not str(kinematics_usd_path).lower().endswith(
                (".usd", ".usda", ".usdc")):
            raise ValueError(
                "GravityCompensator requires kinematics_usd_path to be a USD "
                f"file, got: {kinematics_usd_path}")
        if base_fixture_variant == "floating" and compensated_joint_regex is None:
            # Fixed-base gravity torques are wrong for chains that BEAR the
            # robot's weight: compensating a standing legged robot's stance legs
            # topples it. Whether any chain bears weight is the caller's
            # knowledge, so a floating base demands an explicit scope — pass
            # '.*' only when nothing distal supports the robot (e.g. a
            # wheeled chassis root).
            raise ValueError(
                "GravityCompensator: floating-base kinematics require an "
                "explicit compensated_joint_regex (exclude weight-bearing "
                "chains such as stance legs; '.*' only if none exist).")
        self.device = device
        self.batch_size = batch_size
        self.num_fabric_joints = int(num_fabric_joints)
        self._base_joint_indices = tuple(int(i) for i in base_joint_indices)
        self._use_warp_kernel = bool(use_warp_kernel)
        self._output_mask = torch.ones(
            1, self.num_fabric_joints, dtype=torch.float32, device=device)
        if compensated_joint_regex:
            pattern = re.compile(compensated_joint_regex)
            matched = [
                i for i, name in enumerate(fabric_joint_names)
                if pattern.search(name)
            ]
            self._output_mask.zero_()
            if matched:
                self._output_mask[:, torch.tensor(
                    matched, device=device, dtype=torch.long)] = 1.0
        if self._base_joint_indices:
            for bi in self._base_joint_indices:
                self._output_mask[:, bi] = 0.0

        # Build our own Kinematics — separate from any fabric state.
        self._kin = Kinematics(
            kinematics_usd_path, batch_size,
            thread_across_links=thread_across_links,
            device=device,
            base_fixture_variant=base_fixture_variant,
            usd_variants=usd_variants)
        self._n_kin = int(wp.torch.to_torch(self._kin.cspace2link).shape[0])
        self._num_links = self._kin.num_links

        # Inertials come from the selected USD's MassAPI. newton's finalize()
        # floors near-zero masses up to a solver minimum (~1e-3 kg), so the
        # massless FK/mount frames parse back heavier than authored; left alone
        # those phantom masses add spurious gravity load. Re-read the authored
        # masses/CoM straight from the USD to undo the floor.
        body_mass = wp.torch.to_torch(self._kin.model.body_mass).clone().to(device).float()
        body_com = wp.torch.to_torch(self._kin.model.body_com).clone()
        if body_com.shape[-1] == 7:                # pose (xyz+quat); drop quat
            body_com = body_com[..., :3]
        body_com = body_com.to(device).float()
        self._restore_masses_from_usd(
            kinematics_usd_path, body_mass, body_com, self._kin.urdf_info.usd_variants)
        # Massless FK frames (synthesized sphere/offset frames) can carry a
        # non-finite CoM from newton (first_moment/mass as mass -> 0). They
        # contribute ~0 to gravity load, but 0*inf would poison the torque sum
        # with NaN, so sanitize CoM (and mass) to finite values.
        body_mass = torch.nan_to_num(body_mass, nan=0.0, posinf=0.0, neginf=0.0)
        body_com = torch.nan_to_num(body_com, nan=0.0, posinf=0.0, neginf=0.0)
        self._body_mass = body_mass            # (L,)
        self._body_com_local = body_com        # (L, 3)
        self._body_mass_wp = wp.torch.from_torch(self._body_mass.contiguous())
        self._body_com_local_wp = wp.torch.from_torch(
            self._body_com_local.contiguous(), dtype=wp.vec3)

        # Downstream mask: mask[i, k] = 1 if joint k is revolute AND its child
        # link is upstream-of-or-equal-to link i.
        cspace2link = wp.torch.to_torch(self._kin.cspace2link).long().to(device)
        joint_types = wp.torch.to_torch(self._kin.joint_types).long().to(device)
        ancestry = wp.torch.to_torch(self._kin.link_ancestory_matrix).long().to(device)
        self._cspace2link = cspace2link
        self._mask = build_revolute_upstream_mask(
                cspace2link, joint_types, ancestry,
                self._num_links, _revolute_int(), device)   # (L, n_kin)
        self._mask_wp = wp.torch.from_torch(self._mask.contiguous())
        self._tau_comp_kin_wp = wp.zeros(
            (batch_size, self._n_kin), dtype=float, device=device)
        self._tau_comp_kin = wp.torch.to_torch(self._tau_comp_kin_wp)

        # Fabric ↔ kinematics bookkeeping.
        # Without mimics this is just a name-order remapping.
        self._kin_names = list(self._kin.urdf_info.cspace_names) \
            if hasattr(self._kin, "urdf_info") else list(fabric_joint_names)
        self._has_mimics = bool(mimic_info and mimic_info.get("has_mimics"))
        self._expand_matrix = None
        self._q_kin_to_fabric_idx = None
        if self._has_mimics and mimic_info:
            # Expand matrix from independent to kinematic joints. Mimic
            # rows accumulate onto their master with multiplier weighting.
            indep_names = list(fabric_joint_names)
            indep_name_to_idx = {n: i for i, n in enumerate(indep_names)}
            mimics_raw = mimic_info.get("mimics_raw", {})
            num_full = len(self._kin_names)
            num_indep = len(indep_names)
            T = torch.zeros((num_full, num_indep),
                             dtype=torch.float32, device=device)
            for kin_idx, jname in enumerate(self._kin_names):
                if jname in mimics_raw:
                    info = mimics_raw[jname]
                    master = info["master"]
                    T[kin_idx, indep_name_to_idx[master]] = info["multiplier"]
                else:
                    T[kin_idx, indep_name_to_idx[jname]] = 1.0
            self._expand_matrix = T            # (num_full, num_indep)
        else:
            # No mimics: the kinematics must articulate exactly the fabric joints. A USD variant
            # with more joints (default full hands under a no-hands profile) makes the kernels
            # read the narrower joint vector out of bounds, surfacing far away as a CUDA fault.
            # The one allowed difference is the caller's virtual base: the fabric joints named
            # by ``base_joint_indices`` (a planar mobile base's x / y / yaw) have no physics
            # drive and no kinematic counterpart; their output slots are zeroed above.
            kin_set, fabric_set = set(self._kin_names), set(fabric_joint_names)
            virtual_base = {fabric_joint_names[i] for i in self._base_joint_indices}
            missing = fabric_set - kin_set - virtual_base
            extra = kin_set - fabric_set
            if missing or extra:
                raise ValueError(
                    "GravityCompensator: kinematic joints do not match the fabric joints "
                    f"(missing in kinematics: {sorted(missing)}, "
                    f"extra in kinematics: {sorted(extra)}); pass the "
                    "articulation's usd_variants, and name virtual base joints in "
                    "base_joint_indices.")
            fab_name_to_idx = {n: i for i, n in enumerate(fabric_joint_names)}
            reorder = [fab_name_to_idx[n] for n in self._kin_names
                       if n in fab_name_to_idx]
            self._q_kin_to_fabric_idx = torch.tensor(
                reorder, device=device, dtype=torch.long)
            # Which kin-side indices have a fabric counterpart?
            self._kin_idx_with_fabric = torch.tensor(
                [i for i, n in enumerate(self._kin_names)
                 if n in fab_name_to_idx],
                device=device, dtype=torch.long)

        # Gravity (3,) world frame.
        self._g_world = torch.tensor(
            gravity, dtype=torch.float32, device=device)
        self._gravity_base = self._g_world.expand(batch_size, 3).clone()
        self._gravity_base_wp = wp.from_torch(self._gravity_base, dtype=wp.vec3)
        self._tau_comp_fabric = torch.zeros(
            batch_size, self.num_fabric_joints,
            dtype=torch.float32, device=device)
        self._tau_comp_output = torch.zeros_like(self._tau_comp_fabric)

        # Mimic-handling expand-matrix needs q in kin ordering; precompute the
        # inverse remap (fabric → kin) for the eval call.
        self._q_fabric_to_kin = None
        if self._q_kin_to_fabric_idx is not None:
            # kin[i] = fabric[self._q_kin_to_fabric_idx[i]]; so to go fabric→kin
            # we permute by self._q_kin_to_fabric_idx.
            self._q_fabric_to_kin = self._q_kin_to_fabric_idx

    def _compute_tau_comp_kin_torch_reference(self, active_batch):
        """Torch reference implementation used by tests and debugging."""
        link_transforms = (
            self._kin.batch_link_transforms_torch[:active_batch].detach())
        joint_axes = self._kin.batch_joint_axes_torch[:active_batch].detach()

        # World-frame CoMs.
        link_pos = link_transforms[..., :3]                                  # (B, L, 3)
        link_quat = link_transforms[..., 3:7]                                # (B, L, 4) xyzw
        link_R = _quat_xyzw_to_R(link_quat)                                  # (B, L, 3, 3)
        com_world = link_pos + torch.einsum(
            'blij,lj->bli', link_R, self._body_com_local)                    # (B, L, 3)

        child_offsets = wp.to_torch(self._kin.joint_transforms_in_child_coords)[self._cspace2link, :3]
        pivot_world = link_pos[:, self._cspace2link, :] + torch.einsum(
            "bnij,nj->bni", link_R[:, self._cspace2link], child_offsets)

        # tau_g[k] = sum_i m_i * (g × n_k) · (r_com_i - r_pivot_k)  [load]
        # Return -tau_g (compensation).
        w = torch.linalg.cross(
            self._gravity_base[:active_batch, None, :].expand_as(joint_axes),
            joint_axes, dim=-1)                                              # (B, n_kin, 3)
        w_dot_pivot = (w * pivot_world).sum(-1)                              # (B, n_kin)
        w_dot_com = torch.einsum('bnd,bld->bln', w, com_world)               # (B, L, n_kin)
        masked_m = self._mask * self._body_mass.unsqueeze(-1)                # (L, n_kin)
        tau_g_kin = (masked_m.unsqueeze(0)
                     * (w_dot_com - w_dot_pivot.unsqueeze(1))).sum(1)        # (B, n_kin)
        return -tau_g_kin

    def _restore_masses_from_usd(
        self, usd_path: str, body_mass: torch.Tensor, body_com: torch.Tensor,
        usd_variants: dict[str, str] | None = None,
    ) -> None:
        """Restore authored mass and CoM from the selected, fully composed profile."""
        from pxr import UsdPhysics

        from fabrics_sim.prod.import_usd import _open_stage_with_session_variants

        stage = _open_stage_with_session_variants(usd_path, usd_variants)
        by_name = {}
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.MassAPI):
                continue
            kinematic_only = prim.GetAttribute("fabrics:kinematicOnly")
            if kinematic_only and kinematic_only.Get():
                continue
            api = UsdPhysics.MassAPI(prim)
            m = api.GetMassAttr().Get()
            if m is None:
                continue
            com = api.GetCenterOfMassAttr().Get()
            by_name[prim.GetName()] = (
                float(m),
                [com[0], com[1], com[2]] if com is not None else [0.0, 0.0, 0.0])
        link_names = _list_link_names(self._kin, self._num_links)
        body_mass.zero_()
        body_com.zero_()
        restored = 0
        for i, name in enumerate(link_names):
            if name not in by_name:
                continue
            m, com = by_name[name]
            body_mass[i] = m
            body_com[i] = torch.tensor(com, device=self.device, dtype=torch.float32)
            restored += 1
        print(f"[GravityCompensator] restored {restored} link masses from USD "
              f"MassAPI (undo newton mass floor); total mass="
              f"{body_mass.sum().item():.3f} kg")

    def compute(
        self, q_fabric: torch.Tensor, *, gravity_base: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return per-joint gravity COMPENSATION torque (B, num_fabric_joints).

        Negation of gravity load — i.e. the torque you should apply on
        each joint to cancel gravity at that configuration. Base-joint
        slots are zero. ``gravity_base`` optionally supplies (B, 3) gravity
        vectors in the kinematic root frame, e.g. world gravity rotated by each
        floating robot's measured base orientation. This is joint feedforward,
        not a support wrench or compensation for base acceleration.
        """
        # Map fabric q → kin q. For non-mimic non-reordered robots this is
        # identity; otherwise apply the inverse permutation / expansion.
        q_fabric = q_fabric.detach().contiguous()
        active_batch = q_fabric.shape[0]
        if gravity_base is None:
            self._gravity_base[:active_batch].copy_(self._g_world)
        else:
            if gravity_base.shape != (active_batch, 3):
                raise ValueError("gravity_base must have shape (active_batch, 3)")
            self._gravity_base[:active_batch].copy_(gravity_base)
        if self._has_mimics:
            # q_kin = T · q_fabric  (T is (num_full, num_indep))
            q_kin = q_fabric @ self._expand_matrix.t()
        elif self._q_fabric_to_kin is not None:
            q_kin = q_fabric[:, self._q_fabric_to_kin]
        else:
            q_kin = q_fabric

        # Gravity needs link poses and joint axes only. Avoid jacobians=True here:
        # that would also launch the full (B, links, joints) positional-Jacobian
        # kernel, which is unnecessary in an RL control loop.
        self._kin.eval(wp.torch.from_torch(q_kin.detach().contiguous()))
        self._kin._axes_from_fk_transforms()
        active_batch = int(q_kin.shape[0])
        if self._use_warp_kernel:
            wp.launch(
                kernel=_gravity_compensation_kernel,
                dim=(active_batch, self._n_kin),
                inputs=[
                    self._kin.batch_link_transforms,
                    self._kin.batch_joint_axes,
                    self._kin.cspace2link,
                    self._kin.joint_transforms_in_child_coords,
                    self._body_mass_wp,
                    self._body_com_local_wp,
                    self._mask_wp,
                    self._gravity_base_wp,
                    self._num_links,
                ],
                outputs=[self._tau_comp_kin_wp],
                device=self.device,
            )
            tau_comp_kin = self._tau_comp_kin[:active_batch]
        else:
            tau_comp_kin = self._compute_tau_comp_kin_torch_reference(
                active_batch)

        # Remap kin → fabric ordering.
        if self._has_mimics:
            # Inverse compression: fabric[j] = sum over kin rows where mimic
            # accumulates onto master j with weight. That's T^T applied to
            # the kin vector (this is the chain rule for force/torque).
            tau_comp_fabric = tau_comp_kin @ self._expand_matrix              # (B, num_indep)
        elif self._q_kin_to_fabric_idx is not None:
            # Scatter kin entries into fabric slots.
            tau_comp_fabric = self._tau_comp_fabric[:active_batch]
            tau_comp_fabric.zero_()
            tau_comp_fabric[:, self._q_kin_to_fabric_idx] = (
                tau_comp_kin[:, self._kin_idx_with_fabric])
        else:
            tau_comp_fabric = tau_comp_kin

        out = self._tau_comp_output[:active_batch]
        out.copy_(tau_comp_fabric)
        out.mul_(self._output_mask)
        return out
