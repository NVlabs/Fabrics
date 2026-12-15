"""Verify the analytical Jacobian returned by RobotFrameOriginsTaskMap with
a reference frame against (a) torch autograd and (b) central-difference FD.

Per [[taskmap_jacobian_verification]]: warp FK is float32, so FD floors at
~1e-4. Autograd (which uses warp's registered backward + torch autograd
through the affine ref-frame math) is the definitive check at ~1e-7. Pass
gates on the autograd residual, FD is reported as sanity.

Tested on:
- Kuka's right palm in 'iiwa7_link_3' frame (active transform —
  3 arm joints upstream of the ref link).
- Kuka's right palm in 'iiwa7_link_0' frame (degenerate transform — no
  joints upstream of the ref link; should reduce to world-frame Jacobian).
"""
import sys

import torch

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotFrameOriginsTaskMap
from fabrics_sim.utils.utils import initialize_warp


def autograd_jacobian(taskmap, q):
    """Compute Jacobian of taskmap.forward_position(q)[0] w.r.t. q via
    torch autograd. q shape (1, K) -> J shape (1, output_dim, K)."""
    q = q.detach().clone().requires_grad_(True)
    x, _ = taskmap.forward_position(q, None)  # x: (1, D)
    D = x.shape[1]
    K = q.shape[1]
    J = torch.zeros(1, D, K, device=q.device)
    for d in range(D):
        grad, = torch.autograd.grad(
            x[0, d], q, retain_graph=(d < D - 1), create_graph=False)
        J[0, d] = grad[0]
    return J.detach()


def fd_jacobian(taskmap, q, eps=1e-3):
    """Central-difference Jacobian of taskmap.forward_position(q)[0]."""
    q = q.detach().clone()
    K = q.shape[1]
    x0, _ = taskmap.forward_position(q, None)
    D = x0.shape[1]
    J = torch.zeros(1, D, K, device=q.device)
    for k in range(K):
        q_plus = q.clone(); q_plus[0, k] += eps
        q_minus = q.clone(); q_minus[0, k] -= eps
        x_plus, _ = taskmap.forward_position(q_plus, None)
        x_minus, _ = taskmap.forward_position(q_minus, None)
        J[0, :, k] = (x_plus[0] - x_minus[0]) / (2 * eps)
    return J


def check(label, ref_frame, robot_cfg, palm_frames, autograd_thresh=2e-5):
    device = "cuda:0"
    initialize_warp("0")
    fabric = GlobalFabric(robot_cfg, 1, device, 1./60., graph_capturable=False)
    joint_names = fabric.get_joint_names()
    K = len(joint_names)

    taskmap = RobotFrameOriginsTaskMap(
        urdf_path=fabric.urdf_path, link_names=palm_frames,
        batch_size=1, device=device,
        fabric_cspace_names=joint_names,
        mimic_info=getattr(fabric, "_mimic_info", None),
        reference_frame_name=ref_frame,
    )

    # Use a non-trivial q (default config + random perturbation)
    torch.manual_seed(7)
    q = fabric.default_config.clone() + 0.05 * torch.randn(1, K, device=device)
    # Clip to limits to avoid weird FK
    q = torch.minimum(torch.maximum(
        q, fabric.lower_joint_limits().unsqueeze(0) + 0.01),
        fabric.upper_joint_limits().unsqueeze(0) - 0.01)

    _, J_analytical = taskmap.forward_position(q, None)
    J_autograd = autograd_jacobian(taskmap, q)
    J_fd = fd_jacobian(taskmap, q)

    diff_autograd = (J_analytical - J_autograd).abs().max().item()
    diff_fd = (J_analytical - J_fd).abs().max().item()
    diff_autograd_rms = ((J_analytical - J_autograd) ** 2).mean().sqrt().item()
    diff_fd_rms = ((J_analytical - J_fd) ** 2).mean().sqrt().item()

    print(f"\n=== {label} (ref_frame='{ref_frame}') ===")
    print(f"  analytical vs autograd: max={diff_autograd:.3e}  rms={diff_autograd_rms:.3e}")
    print(f"  analytical vs FD:       max={diff_fd:.3e}  rms={diff_fd_rms:.3e}")
    if diff_autograd > autograd_thresh:
        print(f"  FAIL: autograd residual exceeds {autograd_thresh}")
        return False
    print(f"  PASS")
    return True


def main():
    kuka_palm_frames = [
        "r_palm_ctrl", "r_palm_ctrl_xp", "r_palm_ctrl_xn",
        "r_palm_ctrl_yp", "r_palm_ctrl_yn",
        "r_palm_ctrl_zp", "r_palm_ctrl_zn",
    ]

    ok1 = check("kuka right palm (mid-chain ref link => active transform)",
                "iiwa7_link_3", "kuka_allegro.yaml", kuka_palm_frames)
    ok2 = check("kuka right palm (URDF root => degenerate identity)",
                "iiwa7_link_0", "kuka_allegro.yaml", kuka_palm_frames)
    # Also degenerate but explicit: kuka with reference_frame_name=None
    ok3 = check_world_vs_root_equivalence(kuka_palm_frames, "kuka_allegro.yaml")

    if ok1 and ok2 and ok3:
        print("\nAll Jacobian checks PASSED")
        return 0
    print("\nSome Jacobian checks FAILED")
    return 1


def check_world_vs_root_equivalence(palm_frames, robot_cfg):
    """For a fixed-base robot, ref_frame=<URDF root> must produce a Jacobian
    bit-equivalent to ref_frame=None (legacy world-frame path)."""
    device = "cuda:0"
    initialize_warp("0")
    fabric = GlobalFabric(robot_cfg, 1, device, 1./60., graph_capturable=False)
    joint_names = fabric.get_joint_names()
    K = len(joint_names)

    tm_world = RobotFrameOriginsTaskMap(
        urdf_path=fabric.urdf_path, link_names=palm_frames,
        batch_size=1, device=device,
        fabric_cspace_names=joint_names,
        mimic_info=getattr(fabric, "_mimic_info", None),
        reference_frame_name=None,
    )
    tm_root = RobotFrameOriginsTaskMap(
        urdf_path=fabric.urdf_path, link_names=palm_frames,
        batch_size=1, device=device,
        fabric_cspace_names=joint_names,
        mimic_info=getattr(fabric, "_mimic_info", None),
        reference_frame_name="iiwa7_link_0",
    )

    torch.manual_seed(7)
    q = fabric.default_config.clone() + 0.05 * torch.randn(1, K, device=device)
    x_world, J_world = tm_world.forward_position(q, None)
    x_root, J_root = tm_root.forward_position(q, None)

    diff_x = (x_world - x_root).abs().max().item()
    diff_J = (J_world - J_root).abs().max().item()
    print(f"\n=== kuka world-frame vs URDF-root-frame equivalence ===")
    print(f"  x   max|diff| = {diff_x:.3e}")
    print(f"  J   max|diff| = {diff_J:.3e}")
    ok = (diff_x < 1e-6) and (diff_J < 1e-6)
    print("  PASS" if ok else "  FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(main())
