# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Numerical + stability + graph-capture test for the LDLᵀ fabric inverse.

Checks inverse_pd_matrix_ldlt against torch.inverse on:
  1. well-conditioned random PD matrices,
  2. near-singular PD matrices (deliberately tiny eigenvalues) -> must stay
     finite (no NaN/Inf) -- this is the regime that NaN'd plain Cholesky,
  3. eager vs CUDA-graph-captured replay (bit-equivalence),
and reports the Gauss-Jordan path's accuracy on the same inputs for reference.

    conda run -n isaaclab_main_dextrah --no-capture-output \
        python scripts/test_ldlt_inverse.py
"""
import torch
import warp as wp

from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.utils.math_utils import inverse_pd_matrix_ldlt, inverse_matrix


def make_pd(batch, n, device, cond=None, seed=0):
    """Random symmetric PD batch. If cond is set, force a tiny eigenvalue."""
    g = torch.Generator(device=device).manual_seed(seed)
    M = torch.randn(batch, n, n, generator=g, device=device)
    A = torch.bmm(M, M.transpose(1, 2)) / n + 1e-3 * torch.eye(n, device=device)
    if cond is not None:
        # Eigendecompose and squash the smallest eigenvalue to ~cond * largest.
        w, V = torch.linalg.eigh(A)
        w = w.clone()
        w[:, 0] = w[:, -1] * cond
        A = (V * w.unsqueeze(1)) @ V.transpose(1, 2)
        A = 0.5 * (A + A.transpose(1, 2))  # re-symmetrize
    return A.contiguous()


def residual(A, A_inv):
    I = torch.eye(A.shape[1], device=A.device).expand_as(A)
    return (torch.bmm(A, A_inv) - I).abs().max().item()


def run_ldlt(A):
    B, n = A.shape[0], A.shape[1]
    dev = A.device
    A_inv = torch.zeros_like(A)
    L = torch.zeros_like(A); L_inv = torch.zeros_like(A)
    D = torch.zeros(B, n, device=dev)
    inverse_pd_matrix_ldlt(A, A_inv, L, L_inv, D, str(dev))
    return A_inv


def run_gj(A):
    A_inv = torch.zeros_like(A); scratch = torch.zeros_like(A)
    inverse_matrix(A, A_inv, scratch, str(A.device))
    return A_inv


def main():
    initialize_warp("0")
    dev = "cuda:0"
    B, n = 4096, 23
    print(f"batch={B}, n={n}\n")

    # --- 1. well-conditioned -------------------------------------------------
    A = make_pd(B, n, dev, seed=1)
    li, gi, ti = run_ldlt(A), run_gj(A), torch.inverse(A)
    print("[well-conditioned PD]")
    print(f"  ldlt   |A·A⁻¹−I|_max = {residual(A, li):.3e}   finite={torch.isfinite(li).all().item()}")
    print(f"  gj     |A·A⁻¹−I|_max = {residual(A, gi):.3e}")
    print(f"  vs torch.inverse: ldlt max|Δ| = {(li-ti).abs().max().item():.3e}\n")

    # --- 2. near-singular (tiny eigenvalue) ----------------------------------
    for cond in (1e-4, 1e-6, 1e-9):
        A = make_pd(B, n, dev, cond=cond, seed=2)
        li = run_ldlt(A)
        finite = torch.isfinite(li).all().item()
        print(f"[near-singular cond≈{cond:.0e}]  finite={finite}  "
              f"max|A⁻¹|={li.abs().max().item():.3e}  |A·A⁻¹−I|_max={residual(A, li):.3e}")
    print()

    # --- 3. eager vs captured-graph replay -----------------------------------
    A = make_pd(B, n, dev, seed=3)
    A_inv = torch.zeros_like(A); L = torch.zeros_like(A)
    L_inv = torch.zeros_like(A); D = torch.zeros(B, n, device=dev)
    eager = run_ldlt(A)

    # Bridge warp onto the torch capture stream exactly like capture_fabric.
    torch_stream = torch.cuda.Stream(device=dev)
    warp_stream = wp.stream_from_torch(torch_stream)
    with torch.cuda.stream(torch_stream), wp.ScopedStream(warp_stream):
        for _ in range(3):
            inverse_pd_matrix_ldlt(A, A_inv, L, L_inv, D, dev)
    torch.cuda.synchronize()
    gph = torch.cuda.CUDAGraph()
    with wp.ScopedStream(warp_stream), torch.cuda.graph(gph, stream=torch_stream):
        inverse_pd_matrix_ldlt(A, A_inv, L, L_inv, D, dev)
    gph.replay()
    torch.cuda.synchronize()
    print("[eager vs captured-graph]")
    print(f"  max|Δ| = {(A_inv - eager).abs().max().item():.3e}  finite={torch.isfinite(A_inv).all().item()}")

    # replay picks up in-place input mutation
    A2 = make_pd(B, n, dev, seed=99)
    A.copy_(A2)
    gph.replay(); torch.cuda.synchronize()
    print(f"  after in-place A update, |A·A⁻¹−I|_max = {residual(A, A_inv):.3e}")


if __name__ == "__main__":
    main()
