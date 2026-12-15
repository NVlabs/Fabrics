"""LDU mass-matrix inverse for a PD (not necessarily symmetric) fabric mass.

A fabric root mass need only be positive definite (xᵀAx > 0), which does not
require symmetry. The default 'ldu' inverse factors the FULL matrix (A = L D U)
and inverts it faithfully — matching torch.inverse / gauss_jordan on a
non-symmetric A — without the NaN the symmetric-only 'ldlt' path hits (it reads
one triangle, which for such an A can imply an indefinite matrix whose unpivoted
elimination overflows fp32).
"""

from collections.abc import Iterator

import pytest
import torch
import warp as wp

from fabrics_sim.utils.math_utils import inverse_metric

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="warp inverse runs on a CUDA device"
)

DEVICE = "cuda:0"


@pytest.fixture(autouse=True)
def warp_runtime() -> Iterator[None]:
    """Initialize Warp and order its kernels with the tests' Torch operations."""
    wp.init()
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(DEVICE))):
        yield


def _bufs(batch, n):
    def z3():
        return torch.zeros(batch, n, n, device=DEVICE)

    return {
        "L": z3(),
        "U": z3(),
        "L_inv": z3(),
        "U_inv": z3(),
        "D": torch.zeros(batch, n, device=DEVICE),
        "scratch": z3(),
    }


def _asymmetric_pd(n=23, seed=0):
    """A non-symmetric matrix with PD symmetric part whose single-triangle
    mirror is indefinite — the case that NaNs the symmetric-only LDLᵀ path."""
    torch.manual_seed(seed)
    Q = torch.randn(n, n)
    m_sym = Q @ Q.T + 0.2 * torch.eye(n)
    anti = torch.randn(n, n)
    anti = anti - anti.T
    for scale in (0.5, 1.0, 2.0, 4.0, 8.0):
        A = m_sym + scale * anti
        lower = torch.tril(A, -1)
        mirror = lower + lower.T + torch.diag(torch.diag(A))
        if torch.linalg.eigvalsh(mirror).min() < 0:
            return A
    raise RuntimeError("failed to construct an indefinite-mirror matrix")


def _run(impl, A_cpu, batch=4):
    n = A_cpu.shape[0]
    A = A_cpu.to(DEVICE).unsqueeze(0).repeat(batch, 1, 1).contiguous()
    A_inv = torch.zeros_like(A)
    inverse_metric(impl, A, A_inv, _bufs(batch, n), DEVICE)
    torch.cuda.synchronize()
    return A_inv


def test_ldu_finite_and_matches_full_inverse_on_asymmetric():
    A = _asymmetric_pd()
    assert (A - A.T).abs().max() > 0.1  # genuinely asymmetric
    assert torch.linalg.eigvalsh(0.5 * (A + A.T)).min() > 0  # PD symmetric part
    A_inv = _run("ldu", A)
    assert torch.isfinite(A_inv).all()
    # Matches the FULL inverse (not the symmetric-part inverse).
    ref = torch.inverse(A.double()).to(DEVICE)
    rel = ((A_inv[0].double() - ref).abs().max() / ref.abs().max()).item()
    assert rel < 1e-4


def test_ldu_matches_gauss_jordan_on_asymmetric():
    A = _asymmetric_pd()
    ldu = _run("ldu", A)
    gauss = _run("gauss_jordan", A)
    assert torch.allclose(ldu, gauss, atol=1e-4, rtol=1e-3)


def test_ldu_matches_torch_inverse_on_symmetric():
    torch.manual_seed(1)
    n, batch = 16, 8
    Q = torch.randn(batch, n, n, device=DEVICE)
    A = torch.bmm(Q, Q.transpose(1, 2)) + 0.1 * torch.eye(n, device=DEVICE)
    A_inv = torch.zeros_like(A)
    inverse_metric("ldu", A, A_inv, _bufs(batch, n), DEVICE)
    torch.cuda.synchronize()
    assert torch.allclose(A_inv, torch.inverse(A), atol=1e-4, rtol=1e-3)


def test_ldu_finite_on_near_singular_asymmetric():
    """Near-singular (cond ~1e5) asymmetric PD matrix: no pivoting means no NaN,
    and the inverse still matches the full inverse within fp32 at this
    conditioning. Pivots stay above LDLT_PIVOT_EPS so the floor never fires."""
    torch.manual_seed(2)
    n = 20
    Q, _ = torch.linalg.qr(torch.randn(n, n))
    evals = torch.logspace(-5, 0, n)  # positive, cond ~1e5
    m_sym = (Q * evals) @ Q.T  # symmetric PD, ill-cond
    R = torch.randn(n, n)
    A = m_sym + 1e-3 * (R - R.T)  # small antisymmetric part
    assert (A - A.T).abs().max() > 0  # non-symmetric
    assert torch.linalg.eigvalsh(0.5 * (A + A.T)).min() > 0  # PD symmetric part

    ldu = _run("ldu", A)
    assert torch.isfinite(ldu).all()
    ref = torch.inverse(A.double()).to(DEVICE)
    rel = ((ldu[0].double() - ref).abs().max() / ref.abs().max()).item()
    assert rel < 5e-2  # fp32 at cond ~1e5
    assert torch.allclose(ldu, _run("gauss_jordan", A), atol=5e-2, rtol=5e-2)
