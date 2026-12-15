# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Opt-in eager and CUDA graph checks for the active Cholesky inverse.

Compare inverse_pd_matrix_cholesky with torch.inverse on positive definite
matrices of a large root metric's size (68). Run directly with Python.
"""

import argparse
import sys

import torch
import warp as wp
from fabrics_sim.utils.warp_compat import ensure_warp_torch
ensure_warp_torch()

from fabrics_sim.prod.cuda_stream_utils import setup_torch_to_use_warp_streams
from fabrics_sim.utils.math_utils import inverse_pd_matrix_cholesky

# Warp's runtime needs to be initialized before any wp.from_torch / wp.launch
# call. The fabric does this lazily inside Kinematics.__init__; in this
# direct-primitive test we trigger it explicitly before invoking the kernels.
wp.init()
setup_torch_to_use_warp_streams(verbose=False)


def make_pd_matrix(B, n, device, dtype=torch.float32, cond_scale=1.0, seed=0):
    """Generate B PSD matrices of size n.  A = X · X^T + ε·I where X is random."""
    g = torch.Generator(device=device).manual_seed(seed)
    X = torch.randn(B, n, n, device=device, dtype=dtype, generator=g) * cond_scale
    A = X @ X.transpose(-1, -2) + torch.eye(n, device=device, dtype=dtype).unsqueeze(0) * (n * 0.1)
    return A


def residual_norm(A, A_inv):
    """Per-batch Frobenius norm of (A · A_inv - I)."""
    I = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype).unsqueeze(0).expand_as(A)
    R = torch.bmm(A, A_inv) - I
    return R.flatten(1).norm(dim=1)


_WP_DEVICE = "cuda"


def eager_inverse(A):
    """Eager-mode inverse via the active column-parallel Cholesky path."""
    A_inv = torch.zeros_like(A)
    L = torch.zeros_like(A)
    L_inv = torch.zeros_like(A)
    A_in = A.clone()
    inverse_pd_matrix_cholesky(A_in, A_inv, L, L_inv, _WP_DEVICE)
    return A_inv


def captured_inverse(A_template):
    """Capture the Cholesky inverse into a CUDA graph and replay it."""

    A_buf     = torch.zeros_like(A_template)
    A_inv_buf = torch.zeros_like(A_template)
    L_buf     = torch.zeros_like(A_template)
    L_inv_buf = torch.zeros_like(A_template)

    torch_stream = torch.cuda.Stream(device=A_template.device)
    warp_stream = wp.stream_from_torch(torch_stream)
    torch_stream.wait_stream(torch.cuda.current_stream(A_template.device))

    with torch.cuda.stream(torch_stream), wp.ScopedStream(warp_stream):
        for _ in range(3):
            A_buf.copy_(A_template)
            inverse_pd_matrix_cholesky(A_buf, A_inv_buf, L_buf, L_inv_buf, _WP_DEVICE)

    torch.cuda.current_stream(A_template.device).wait_stream(torch_stream)
    g = torch.cuda.CUDAGraph()
    with wp.ScopedStream(warp_stream), torch.cuda.graph(g, stream=torch_stream):
        inverse_pd_matrix_cholesky(A_buf, A_inv_buf, L_buf, L_inv_buf, _WP_DEVICE)

    A_buf.copy_(A_template)
    g.replay()
    torch.cuda.synchronize()
    return A_inv_buf.clone()


def _check(A, ref, atol_resid, atol_cross):
    """Compute eager and graph inverses, report residual and cross-diff."""
    try:
        A_inv_e = eager_inverse(A)
    except Exception as e:
        print(f"  EAGER: EXCEPTION {e!r}")
        return False, False

    r = residual_norm(A, A_inv_e).max().item()
    d = (A_inv_e - ref).abs().max().item()
    eager_ok = (r < atol_resid) and (d < atol_cross)
    print(f"  EAGER  residual={r:.3e}, |Δ vs torch.inverse|max={d:.3e}  "
          f"{'PASS' if eager_ok else 'FAIL'}")

    try:
        A_inv_g = captured_inverse(A)
    except Exception as e:
        print(f"  GRAPH: EXCEPTION {e!r}")
        return eager_ok, False

    if not torch.isfinite(A_inv_g).all():
        print(f"  GRAPH: non-finite output")
        return eager_ok, False

    r_g = residual_norm(A, A_inv_g).max().item()
    d_g = (A_inv_g - A_inv_e).abs().max().item()
    graph_ok = (r_g < atol_resid) and (d_g < atol_cross)
    print(f"  GRAPH  residual={r_g:.3e}, |Δ vs eager|max={d_g:.3e}  "
          f"{'PASS' if graph_ok else 'FAIL'}")

    return eager_ok, graph_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch",   type=int,   default=2)
    ap.add_argument("--n",       type=int,   default=68,    help="mat dim")
    ap.add_argument("--seed",    type=int,   default=0)
    ap.add_argument("--n-cases", type=int,   default=3)
    ap.add_argument("--atol-residual", type=float, default=1e-3,
                    help="max |A·A_inv - I|_F per batch")
    ap.add_argument("--atol-cross",    type=float, default=1e-3,
                    help="max |Δ A_inv| against the reference")
    args = ap.parse_args()

    overall = []
    for case in range(args.n_cases):
        print(f"\n========== case {case} ==========")
        A = make_pd_matrix(args.batch, args.n, "cuda", seed=args.seed + case)
        ref = torch.inverse(A)
        eager_ok, graph_ok = _check(
            A, ref,
            atol_resid=args.atol_residual, atol_cross=args.atol_cross)
        overall.extend([eager_ok, graph_ok])
    if not all(overall):
        sys.exit(1)
    print("\n[ALL PASS]")


if __name__ == "__main__":
    main()
