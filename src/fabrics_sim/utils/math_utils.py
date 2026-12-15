import torch
import warp as wp
from fabrics_sim.utils.warp_compat import ensure_warp_torch

ensure_warp_torch()

# Kernel for projecting batch_qdd such that all elements are within accel limits
@wp.kernel
def accel_constraint_proj_kernel(
        # inputs
        batch_qdd: wp.array(dtype=float, ndim=2),
        cspace_dim: int,
        accel_limits: wp.array(dtype=float, ndim=1),
        # output (can be the same as the corresponding batch_qdd input)
        batch_qdd_scaled: wp.array(dtype=float, ndim=2)):
    batch_index = wp.tid()
    min_scalar = float(1.)

# Column-parallel Cholesky kernels used by inverse_pd_matrix_cholesky.

@wp.kernel
def cholesky_diag_kernel(
    A: wp.array(dtype=float, ndim=3),
    col: int,
    L: wp.array(dtype=float, ndim=3)):
    """Compute the diagonal entry L[col, col] for a single column.

    Launch dim=(batch_size,) — one thread per batch element. Depends on
    L[col, 0..col-1] which must have been written by previous columns'
    off-diagonal kernel launches.
    """
    batch_index = wp.tid()
    j = col
    s = float(0.)
    for k in range(j):
        s = s + L[batch_index, j, k] * L[batch_index, j, k]
    L[batch_index, j, j] = wp.sqrt(A[batch_index, j, j] - s)


@wp.kernel
def cholesky_offdiag_kernel(
    A: wp.array(dtype=float, ndim=3),
    col: int,
    L: wp.array(dtype=float, ndim=3)):
    """Compute the off-diagonal entries L[col+1..dim-1, col] in parallel.

    Launch dim=(batch_size, dim - col - 1) — one thread per off-diagonal
    entry below the diagonal of this column. Depends on L[*, 0..col-1]
    (previous columns) and on this column's diagonal L[col, col] (just
    written by ``cholesky_diag_kernel``).
    """
    batch_index, i_off = wp.tid()
    j = col
    i = j + 1 + i_off
    s = float(0.)
    for k in range(j):
        s = s + L[batch_index, i, k] * L[batch_index, j, k]
    L[batch_index, i, j] = (A[batch_index, i, j] - s) / L[batch_index, j, j]


@wp.kernel
def inverse_lower_triangular_matrix_col_parallel(
    L: wp.array(dtype=float, ndim=3),
    dim: int,
    L_inv: wp.array(dtype=float, ndim=3)):
    """Column-parallel lower-triangular inverse.

    Launch dim=(batch_size, dim) — one thread per output column. Each thread
    owns column ``i`` of L_inv and fills it top-down (rows i, i+1, ..., dim-1).
    Within a column the entries have sequential dependencies, but DIFFERENT
    columns are independent — they only read L (not other L_inv columns), so
    all ``dim`` threads can run concurrently with no race.
    """
    batch_index, col = wp.tid()
    i = col  # this thread owns column i of L_inv

    L_inv[batch_index, i, i] = 1. / L[batch_index, i, i]
    for j in range(i + 1, dim):
        s = float(0.)
        for k in range(i, j):
            s = s - L[batch_index, j, k] * L_inv[batch_index, k, i]
        L_inv[batch_index, j, i] = s / L[batch_index, j, j]


@wp.kernel
def inverse_matrix_init_kernel(
    A: wp.array(dtype=float, ndim=3),
    dim: int,
    scratch: wp.array(dtype=float, ndim=3),
    A_inv: wp.array(dtype=float, ndim=3),
):
    batch_index, row = wp.tid()

    for col in range(dim):
        scratch[batch_index, row, col] = A[batch_index, row, col]
        if row == col:
            A_inv[batch_index, row, col] = 1.0
        else:
            A_inv[batch_index, row, col] = 0.0


@wp.kernel
def inverse_matrix_pivot_scale_kernel(
    dim: int,
    col: int,
    pivot_eps: float,
    scratch: wp.array(dtype=float, ndim=3),
    A_inv: wp.array(dtype=float, ndim=3),
):
    batch_index = wp.tid()

    pivot_row = col
    pivot_abs = wp.abs(scratch[batch_index, col, col])
    for row in range(col + 1, dim):
        candidate_abs = wp.abs(scratch[batch_index, row, col])
        if candidate_abs > pivot_abs:
            pivot_abs = candidate_abs
            pivot_row = row

    if pivot_row != col:
        for k in range(dim):
            tmp = scratch[batch_index, col, k]
            scratch[batch_index, col, k] = scratch[batch_index, pivot_row, k]
            scratch[batch_index, pivot_row, k] = tmp

            tmp_inv = A_inv[batch_index, col, k]
            A_inv[batch_index, col, k] = A_inv[batch_index, pivot_row, k]
            A_inv[batch_index, pivot_row, k] = tmp_inv

    pivot = scratch[batch_index, col, col]
    if wp.abs(pivot) < pivot_eps:
        if pivot < 0.0:
            pivot = -pivot_eps
        else:
            pivot = pivot_eps

    inv_pivot = 1.0 / pivot
    for k in range(dim):
        scratch[batch_index, col, k] = scratch[batch_index, col, k] * inv_pivot
        A_inv[batch_index, col, k] = A_inv[batch_index, col, k] * inv_pivot


@wp.kernel
def inverse_matrix_eliminate_kernel(
    dim: int,
    col: int,
    scratch: wp.array(dtype=float, ndim=3),
    A_inv: wp.array(dtype=float, ndim=3),
):
    batch_index, row = wp.tid()

    if row != col:
        factor = scratch[batch_index, row, col]
        for k in range(dim):
            scratch[batch_index, row, k] = (
                scratch[batch_index, row, k]
                - factor * scratch[batch_index, col, k]
            )
            A_inv[batch_index, row, k] = (
                A_inv[batch_index, row, k]
                - factor * A_inv[batch_index, col, k]
            )


def _issue_col_parallel_launches(A_wp, L_wp, L_inv_wp, batch_size, mat_dim, device):
    """Issue all warp kernels for one column-parallel Cholesky + inverse.

    Cholesky factorization runs column-by-column with two kernels per column
    (diagonal then off-diagonal). Inverse is one kernel with all columns
    independent. Total: 2*mat_dim + 1 kernel launches per call, all recorded
    into the captured graph at capture time (no Python on replay).
    """
    for j in range(mat_dim):
        wp.launch(kernel=cholesky_diag_kernel,
                  dim=(batch_size,),
                  inputs=[A_wp, j],
                  outputs=[L_wp],
                  device=device)
        if j < mat_dim - 1:
            wp.launch(kernel=cholesky_offdiag_kernel,
                      dim=(batch_size, mat_dim - j - 1),
                      inputs=[A_wp, j],
                      outputs=[L_wp],
                      device=device)

    wp.launch(kernel=inverse_lower_triangular_matrix_col_parallel,
              dim=(batch_size, mat_dim),
              inputs=[L_wp, mat_dim],
              outputs=[L_inv_wp],
              device=device)


def inverse_matrix(A, A_inv, scratch, device):
    """Invert a general matrix into a preallocated buffer using partial pivoting."""
    # The graph-capturable Fabric path needs to match the eager path in
    # ``BaseFabric.eval_natural``. The combined fabric metric can be finite and
    # invertible without being positive definite. torch.inverse has the right
    # semantics but is not CUDA-graph-capture safe on this stack, so use a
    # general Warp inverse and write into the preallocated output buffer.
    batch_size = A.shape[0]
    mat_dim = A.shape[1]
    A_wp = wp.torch.from_torch(A)
    scratch_wp = wp.torch.from_torch(scratch)
    A_inv_wp = wp.torch.from_torch(A_inv)

    wp.launch(
        kernel=inverse_matrix_init_kernel,
        dim=(batch_size, mat_dim),
        inputs=[A_wp, mat_dim],
        outputs=[scratch_wp, A_inv_wp],
        device=device,
    )
    for col in range(mat_dim):
        wp.launch(
            kernel=inverse_matrix_pivot_scale_kernel,
            dim=(batch_size,),
            inputs=[mat_dim, col, 1.0e-8],
            outputs=[scratch_wp, A_inv_wp],
            device=device,
        )
        wp.launch(
            kernel=inverse_matrix_eliminate_kernel,
            dim=(batch_size, mat_dim),
            inputs=[mat_dim, col],
            outputs=[scratch_wp, A_inv_wp],
            device=device,
        )


# =============================================================================
# LDLᵀ inverse for the (symmetric positive-definite) fabric mass matrix.
# =============================================================================
#
# The combined fabric metric is PD but is NOT guaranteed symmetric (only its
# symmetric part need be PD). LDLᵀ here is the fast path for the SYMMETRIC case;
# for a non-symmetric metric use ``inverse_pd_matrix_ldu`` below, which reads
# both triangles and inverts the full matrix. LDLᵀ can have very small
# eigenvalues at times. Plain Cholesky (LLᵀ) takes ``sqrt(A[j,j] - s)`` which
# round-off can push slightly negative near a tiny eigenvalue -> NaN. LDLᵀ
# (A = L D Lᵀ, L unit lower-triangular, D diagonal) avoids the square root
# entirely: the pivots live in D and we floor each one at a small POSITIVE
# epsilon so ``1/D[j]`` stays finite without ever taking a root. Because A is
# (assumed) symmetric PD, no symmetric pivoting is needed for stability.
#
# Cost vs the general Gauss-Jordan ``inverse_matrix``: LDLᵀ exploits symmetry
# (reads only the lower triangle, ~half the arithmetic) and the elimination is
# the well-parallelized column kernels below rather than a batch-only pivot
# scan. Final inverse is A⁻¹ = L⁻ᵀ D⁻¹ L⁻¹ — one column-parallel triangular
# inverse (reused from the Cholesky path) plus a single batched matmul.

# Pivot floor (absolute). Matches the regularization strength of the
# Gauss-Jordan path's 1e-8; only triggers for genuinely tiny eigenvalues, and
# 1/1e-8 = 1e8 is comfortably finite in fp32.
LDLT_PIVOT_EPS = 1.0e-8


@wp.kernel
def ldlt_diag_kernel(
    A: wp.array(dtype=float, ndim=3),
    col: int,
    pivot_eps: float,
    L: wp.array(dtype=float, ndim=3),
    D: wp.array(dtype=float, ndim=2)):
    """Compute pivot D[col] and set unit diagonal L[col, col] = 1.

    Launch dim=(batch_size,) — one thread per batch element. Depends on
    L[col, 0..col-1] and D[0..col-1] written by previous columns.
    """
    batch_index = wp.tid()
    j = col
    s = float(0.)
    for k in range(j):
        s = s + L[batch_index, j, k] * L[batch_index, j, k] * D[batch_index, k]
    d = A[batch_index, j, j] - s
    # PD guarantee says d > 0; floor protects 1/d from tiny eigenvalues and is
    # robust to round-off pushing a near-zero pivot slightly negative. No sqrt.
    if d < pivot_eps:
        d = pivot_eps
    D[batch_index, j] = d
    L[batch_index, j, j] = 1.0


@wp.kernel
def ldlt_offdiag_kernel(
    A: wp.array(dtype=float, ndim=3),
    col: int,
    D: wp.array(dtype=float, ndim=2),
    L: wp.array(dtype=float, ndim=3)):
    """Compute the sub-diagonal entries L[col+1..dim-1, col] in parallel.

    Launch dim=(batch_size, dim - col - 1) — one thread per sub-diagonal entry
    of this column. Depends on L[*, 0..col-1] / D[0..col-1] (previous columns)
    and on D[col] (just written by ``ldlt_diag_kernel``). D[col] is already
    floored positive, so the division is safe.

    Reads only the lower triangle — LDLᵀ assumes A is symmetric. For a possibly
    non-symmetric (but PD) metric use ``inverse_pd_matrix_ldu`` instead: it
    factors the full matrix (A = L D U) and inverts it faithfully.
    """
    batch_index, i_off = wp.tid()
    j = col
    i = j + 1 + i_off
    s = float(0.)
    for k in range(j):
        s = s + L[batch_index, i, k] * L[batch_index, j, k] * D[batch_index, k]
    L[batch_index, i, j] = (A[batch_index, i, j] - s) / D[batch_index, j]


def inverse_pd_matrix_ldlt(A, A_inv, L, L_inv, D, device):
    """Graph-safe inverse of a symmetric PD matrix via LDLᵀ.

    NOT selectable through ``inverse_metric`` — LDLᵀ assumes symmetry and NaNs
    on the fabric metric (which is only guaranteed PD, not symmetric); use
    ``inverse_pd_matrix_ldu``. Kept here for the genuinely-symmetric case and as
    the faster reference (~half of LDU's arithmetic).

    A⁻¹ = L⁻ᵀ D⁻¹ L⁻¹ with A = L D Lᵀ (L unit lower-triangular). All buffers
    are caller-preallocated (no allocation inside the captured region). The
    Python ``for`` loop issues 2*mat_dim + 1 warp launches that are recorded
    into the CUDA graph at capture time; no Python runs on replay.

    Args:
        A:     (B, n, n) symmetric PD input. (Non-symmetric A is not supported
               here — use ``inverse_pd_matrix_ldu``.)
        A_inv: (B, n, n) output buffer (written in place).
        L:     (B, n, n) scratch for the unit lower-triangular factor.
        L_inv: (B, n, n) scratch for L⁻¹.
        D:     (B, n)    scratch for the diagonal pivots.
    """
    batch_size = A.shape[0]
    mat_dim = A.shape[1]

    # Upper triangles of L / L_inv are never written by the kernels below; zero
    # them so the final matmul sees a clean (unit) lower-triangular factor.
    L.zero_()
    L_inv.zero_()

    A_wp = wp.torch.from_torch(A)
    L_wp = wp.torch.from_torch(L)
    L_inv_wp = wp.torch.from_torch(L_inv)
    D_wp = wp.torch.from_torch(D)

    # LDLᵀ factorization, column by column.
    for j in range(mat_dim):
        wp.launch(kernel=ldlt_diag_kernel,
                  dim=(batch_size,),
                  inputs=[A_wp, j, LDLT_PIVOT_EPS],
                  outputs=[L_wp, D_wp],
                  device=device)
        if j < mat_dim - 1:
            wp.launch(kernel=ldlt_offdiag_kernel,
                      dim=(batch_size, mat_dim - j - 1),
                      inputs=[A_wp, j, D_wp],
                      outputs=[L_wp],
                      device=device)

    # L⁻¹ (column-parallel; reuses the Cholesky-path kernel — L has unit
    # diagonal so its divisions by L[j,j] are divisions by 1).
    wp.launch(kernel=inverse_lower_triangular_matrix_col_parallel,
              dim=(batch_size, mat_dim),
              inputs=[L_wp, mat_dim],
              outputs=[L_inv_wp],
              device=device)

    # A⁻¹ = L⁻ᵀ D⁻¹ L⁻¹. Fold D⁻¹ into the rows of L⁻¹ (row i scaled by
    # 1/D[i]), then one batched matmul. D is floored positive so 1/D is finite.
    # torch elementwise + bmm are CUDA-graph-capture safe (unlike torch.inverse).
    scaled = (1.0 / D).unsqueeze(2) * L_inv
    A_inv.copy_(torch.bmm(L_inv.transpose(1, 2), scaled))


# =============================================================================
# LDU inverse for a (possibly non-symmetric) PD fabric mass matrix.
# =============================================================================
#
# A fabric root mass only needs to be positive definite (xᵀAx > 0), which does
# NOT imply symmetry: A can be non-symmetric while its symmetric part is
# symmetric-PD. LDLᵀ assumes symmetry and NaNs on such an A. LDU is the
# non-symmetric generalization: A = L D U with L unit-lower, U unit-upper, D
# diagonal, and A⁻¹ = U⁻¹ D⁻¹ L⁻¹. It inverts the FULL matrix (matches
# Gauss-Jordan) rather than symmetrizing it.
#
# No pivoting is needed, so there is no NaN mode: for a matrix with PD symmetric
# part every leading principal submatrix also has PD symmetric part, hence
# positive determinant, so every pivot D[k] = det(A_k)/det(A_{k-1}) > 0 and the
# growth factor of unpivoted elimination is bounded. Cost is ~2x LDLᵀ (both L
# and U, two triangular inverses) but still skips Gauss-Jordan's per-column
# pivot scan.


@wp.kernel
def ldu_diag_kernel(
    A: wp.array(dtype=float, ndim=3),
    col: int,
    pivot_eps: float,
    L: wp.array(dtype=float, ndim=3),
    U: wp.array(dtype=float, ndim=3),
    D: wp.array(dtype=float, ndim=2)):
    """Pivot D[col] and unit diagonals L[col,col] = U[col,col] = 1.

    Launch dim=(batch_size,). Depends on L[col, 0..col-1], U[0..col-1, col],
    D[0..col-1] from previous columns.
    """
    batch_index = wp.tid()
    j = col
    s = float(0.)
    for k in range(j):
        s = s + L[batch_index, j, k] * D[batch_index, k] * U[batch_index, k, j]
    d = A[batch_index, j, j] - s
    # PD symmetric part => d > 0; floor guards 1/d against round-off only.
    if d < pivot_eps:
        d = pivot_eps
    D[batch_index, j] = d
    L[batch_index, j, j] = 1.0
    U[batch_index, j, j] = 1.0


@wp.kernel
def ldu_offdiag_kernel(
    A: wp.array(dtype=float, ndim=3),
    col: int,
    D: wp.array(dtype=float, ndim=2),
    L: wp.array(dtype=float, ndim=3),
    U: wp.array(dtype=float, ndim=3)):
    """Fused L[col+1..dim-1, col] and U[col, col+1..dim-1] in one launch.

    Valid because the two are mutually independent: both read only columns
    < col of L/U plus D[0..col] — neither reads what the other writes this
    column. Halves the per-column launch count vs separate lower/upper.
    """
    batch_index, i_off = wp.tid()
    j = col
    i = j + 1 + i_off
    s_l = float(0.)
    s_u = float(0.)
    for k in range(j):
        d_k = D[batch_index, k]
        s_l = s_l + L[batch_index, i, k] * d_k * U[batch_index, k, j]
        s_u = s_u + L[batch_index, j, k] * d_k * U[batch_index, k, i]
    L[batch_index, i, j] = (A[batch_index, i, j] - s_l) / D[batch_index, j]
    U[batch_index, j, i] = (A[batch_index, j, i] - s_u) / D[batch_index, j]


@wp.kernel
def inverse_unit_lower_triangular_transposed_kernel(
    L: wp.array(dtype=float, ndim=3),
    dim: int,
    L_inv_T: wp.array(dtype=float, ndim=3)):
    """Column-parallel lower-triangular inverse with L⁻¹ stored TRANSPOSED.

    Launch dim=(batch_size, dim) — thread (b, i) owns column i of L⁻¹, stored
    as row i of L_inv_T so every read/write in the k-loop is row-contiguous
    (the column-major variant strides by ``dim`` on each access).
    """
    batch_index, i = wp.tid()
    L_inv_T[batch_index, i, i] = 1. / L[batch_index, i, i]
    for j in range(i + 1, dim):
        s = float(0.)
        for k in range(i, j):
            s = s - L[batch_index, j, k] * L_inv_T[batch_index, i, k]
        L_inv_T[batch_index, i, j] = s / L[batch_index, j, j]


@wp.kernel
def inverse_unit_upper_triangular_transposed_kernel(
    U: wp.array(dtype=float, ndim=3),
    dim: int,
    U_inv_T: wp.array(dtype=float, ndim=3)):
    """Column-parallel upper-triangular inverse with U⁻¹ stored TRANSPOSED.

    Launch dim=(batch_size, dim) — thread (b, j) owns column j of U⁻¹, stored
    as row j of U_inv_T; reads of U_inv_T in the k-loop are row-contiguous.
    """
    batch_index, j = wp.tid()
    U_inv_T[batch_index, j, j] = 1.0 / U[batch_index, j, j]
    for i_off in range(j):
        i = j - 1 - i_off
        s = float(0.)
        for k in range(i + 1, j + 1):
            s = s - U[batch_index, i, k] * U_inv_T[batch_index, j, k]
        U_inv_T[batch_index, j, i] = s / U[batch_index, i, i]


def inverse_pd_matrix_ldu(A, A_inv, L, U, L_inv, U_inv, D, device):
    """Graph-safe inverse of a PD (not necessarily symmetric) matrix via LDU.

    A⁻¹ = U⁻¹ D⁻¹ L⁻¹ with A = L D U (L unit-lower, U unit-upper). Inverts the
    full matrix, so it matches Gauss-Jordan on a non-symmetric A. All buffers are
    caller-preallocated; the Python ``for`` loop issues 2*mat_dim - 1 factor
    launches (mat_dim diag + mat_dim-1 fused off-diag) plus two triangular-inverse
    launches, all recorded into the graph.

    Args:
        A:     (B, n, n) input with PD symmetric part.
        A_inv: (B, n, n) output buffer (written in place).
        L:     (B, n, n) scratch for the unit lower-triangular factor.
        U:     (B, n, n) scratch for the unit upper-triangular factor.
        L_inv: (B, n, n) scratch storing the transpose of L⁻¹.
        U_inv: (B, n, n) scratch storing the transpose of U⁻¹.
        D:     (B, n)    scratch for the diagonal pivots.
    """
    batch_size = A.shape[0]
    mat_dim = A.shape[1]

    # The kernels only write each factor's own triangle; zero the rest.
    L.zero_()
    U.zero_()
    L_inv.zero_()
    U_inv.zero_()

    A_wp = wp.torch.from_torch(A)
    L_wp = wp.torch.from_torch(L)
    U_wp = wp.torch.from_torch(U)
    L_inv_wp = wp.torch.from_torch(L_inv)
    U_inv_wp = wp.torch.from_torch(U_inv)
    D_wp = wp.torch.from_torch(D)

    for j in range(mat_dim):
        wp.launch(kernel=ldu_diag_kernel,
                  dim=(batch_size,),
                  inputs=[A_wp, j, LDLT_PIVOT_EPS],
                  outputs=[L_wp, U_wp, D_wp],
                  device=device)
        if j < mat_dim - 1:
            wp.launch(kernel=ldu_offdiag_kernel,
                      dim=(batch_size, mat_dim - j - 1),
                      inputs=[A_wp, j, D_wp],
                      outputs=[L_wp, U_wp],
                      device=device)

    # Triangular inverses, each stored TRANSPOSED in its buffer so the kernels'
    # inner loops are row-contiguous (the plain column-parallel variants stride
    # by mat_dim on every access).
    wp.launch(kernel=inverse_unit_lower_triangular_transposed_kernel,
              dim=(batch_size, mat_dim),
              inputs=[L_wp, mat_dim], outputs=[L_inv_wp], device=device)
    wp.launch(kernel=inverse_unit_upper_triangular_transposed_kernel,
              dim=(batch_size, mat_dim),
              inputs=[U_wp, mat_dim], outputs=[U_inv_wp], device=device)

    # A⁻¹ = U⁻¹ D⁻¹ L⁻¹. With TL := L⁻¹ᵀ and TU := U⁻¹ᵀ as stored, that is
    # TUᵀ @ (TL · diag(1/D))ᵀ — scale TL's columns by 1/D, then one batched
    # matmul on transposed views (cuBLAS handles the TT layout natively).
    scaled = L_inv * (1.0 / D).unsqueeze(1)
    A_inv.copy_(torch.bmm(U_inv.transpose(1, 2), scaled.transpose(1, 2)))


def inverse_pd_matrix_cholesky(A, A_inv, L, L_inv, device):
    """Graph-safe inverse of a symmetric PD matrix via column-parallel Cholesky.

    A⁻¹ = L⁻ᵀ L⁻¹ with A = L Lᵀ. Reuses the column-parallel Cholesky +
    triangular-inverse kernels. NOTE: takes a square root of each pivot, so a
    near-zero eigenvalue whose pivot round-offs slightly negative yields NaN —
    prefer ``inverse_pd_matrix_ldlt`` for metrics with small eigenvalues. Kept
    as a selectable option for benchmarking / parity with the legacy path.

    Args:
        A:     (B, n, n) symmetric PD input.
        A_inv: (B, n, n) output buffer (written in place).
        L:     (B, n, n) scratch for the lower-triangular Cholesky factor.
        L_inv: (B, n, n) scratch for L⁻¹.
    """
    batch_size = A.shape[0]
    mat_dim = A.shape[1]
    L.zero_()
    L_inv.zero_()
    A_wp = wp.torch.from_torch(A)
    L_wp = wp.torch.from_torch(L)
    L_inv_wp = wp.torch.from_torch(L_inv)
    _issue_col_parallel_launches(A_wp, L_wp, L_inv_wp, batch_size, mat_dim, device)
    A_inv.copy_(torch.bmm(L_inv.transpose(1, 2), L_inv))


def inverse_metric(impl, A, A_inv, bufs, device):
    """Dispatch the system mass-matrix inverse by implementation name.

    Writes the result into the preallocated ``A_inv`` (no allocation of the
    output). ``bufs`` is a dict of preallocated scratch tensors:
    ``{"L", "U", "L_inv", "U_inv", "D", "scratch"}`` (only the ones the chosen
    impl needs are read). All warp-based options are CUDA-graph-capture safe;
    ``"torch"`` is NOT capturable and is intended for the eager reference path.

    impl:
        "diagonal"     - exact elementwise inverse for explicitly diagonal metrics.
                         The caller must guarantee zero off-diagonal entries.
        "ldu"          - LDU of the full matrix (default; PD but not necessarily
                         symmetric, no pivoting -> no NaN, inverts the full A).
                         See inverse_pd_matrix_ldu.
        "cholesky"     - column-parallel Cholesky (symmetric PD; sqrt -> NaN
                         risk on near-singular). See inverse_pd_matrix_cholesky.
        "gauss_jordan" - general inverse w/ partial pivoting (no PD assumption,
                         slowest). See inverse_matrix.
        "torch"        - torch.inverse (eager reference only; not capturable).
        "torch_cusolver" - torch.linalg.inv_ex on the cuSOLVER backend: batched LU, capturable,
                         no error-check sync (NaN on a singular metric instead of an exception).
                         First use sets PyTorch's preferred CUDA linalg library to cuSOLVER
                         process-wide, affecting other operations that honor this preference;
                         the previous preference is not restored.

    NOTE: LDLᵀ ("ldlt") is intentionally NOT selectable — it assumes symmetry
    and NaNs on the fabric metric, which is only guaranteed PD (not symmetric);
    "ldu" supersedes it. ``inverse_pd_matrix_ldlt`` and its kernels are kept in
    this module for reference / the symmetric-only case, but are not wired here.
    """
    if impl == "diagonal":
        A_inv.zero_()
        diagonal = A.diagonal(dim1=1, dim2=2)
        output = A_inv.diagonal(dim1=1, dim2=2)
        if torch.is_grad_enabled() and A.requires_grad:
            output.copy_(diagonal.reciprocal())
        else:
            torch.reciprocal(diagonal, out=output)
    elif impl == "ldu":
        inverse_pd_matrix_ldu(A, A_inv, bufs["L"], bufs["U"], bufs["L_inv"],
                              bufs["U_inv"], bufs["D"], device)
    elif impl == "cholesky":
        inverse_pd_matrix_cholesky(A, A_inv, bufs["L"], bufs["L_inv"], device)
    elif impl == "gauss_jordan":
        inverse_matrix(A, A_inv, bufs["scratch"], device)
    elif impl == "torch":
        A_inv.copy_(torch.inverse(A))
    elif impl == "torch_cusolver":
        # Batched cuSOLVER/cuBLAS LU inverse without the error-check sync: graph-capturable and ~6 ms for
        # 4096 x 75 x 75 (the warp LDU path above spends ~90 ms there, one thread per matrix). MAGMA, the
        # default backend, asserts on large batches and cannot capture, so the backend is pinned here.
        _prefer_cusolver()
        A_inv.copy_(torch.linalg.inv_ex(A, check_errors=False)[0])
    else:
        raise ValueError(
            f"unknown inverse impl {impl!r}; expected one of "
            "'diagonal', 'ldu', 'cholesky', 'gauss_jordan', 'torch', 'torch_cusolver'.")


_CUSOLVER_PINNED = False


def _prefer_cusolver():
    global _CUSOLVER_PINNED
    if not _CUSOLVER_PINNED:
        torch.backends.cuda.preferred_linalg_library("cusolver")
        _CUSOLVER_PINNED = True
