# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Implements a base map for taskmaps whose Jacobian is diagonal.
"""

import torch
import warp as wp

from fabrics_sim.taskmaps.maps_base import BaseMap


@wp.kernel
def accumulate_diagonal_pullback(
    acc: wp.array(dtype=wp.float32, ndim=3),
    metric: wp.array(dtype=wp.float32, ndim=3),
    scale: wp.array(dtype=wp.float32),
) -> None:
    batch, row, col = wp.tid()
    # Preserve the two rounded products and final addition of the Torch path.
    pulled = (scale[row] * metric[batch, row, col]) * scale[col]
    acc[batch, row, col] = acc[batch, row, col] + pulled


wp.set_module_options({"enable_backward": False, "fuse_fp": False})


class DiagonalJacobianMap(BaseMap):
    """Base for maps whose Jacobian is diagonal (d == n). Subclasses set
    ``self.jac_diag`` (n,) = the Jacobian diagonal, and the pullbacks reduce to
    elementwise scaling — bit-identical to Jᵀ M J / Jᵀ f (the off-diagonal
    Jacobian terms are exactly zero) but with no matmul."""

    def pullback_metric(self, leaf_metric, jac):
        # (Jᵀ M J)_ij = s_i M_ij s_j; match the bmm's multiply order exactly.
        s = self.jac_diag
        return (s.view(1, -1, 1) * leaf_metric) * s.view(1, 1, -1)

    def pullback_force(self, leaf_force, jac):
        return self.jac_diag.view(1, -1) * leaf_force

    def pullback_metric_into(
        self, acc: torch.Tensor, leaf_metric: torch.Tensor, jac: torch.Tensor
    ) -> None:
        s = self.jac_diag
        needs_grad = torch.is_grad_enabled() and (
            acc.requires_grad or leaf_metric.requires_grad or s.requires_grad
        )
        if (
            acc.is_cuda
            and leaf_metric.shape == acc.shape
            and acc.dtype == leaf_metric.dtype == s.dtype == torch.float32
            and not needs_grad
        ):
            wp.launch(
                accumulate_diagonal_pullback,
                dim=acc.shape,
                inputs=[wp.from_torch(acc), wp.from_torch(leaf_metric), wp.from_torch(s)],
                stream=wp.stream_from_torch(torch.cuda.current_stream(acc.device)),
            )
            return
        acc.add_((s.view(1, -1, 1) * leaf_metric) * s.view(1, 1, -1))

    def pullback_force_into(
        self, acc: torch.Tensor, leaf_force: torch.Tensor, jac: torch.Tensor
    ) -> None:
        acc.add_(self.jac_diag.view(1, -1) * leaf_force)

    def map_velocity(self, qd: torch.Tensor, jac: torch.Tensor) -> torch.Tensor:
        return self.jac_diag.view(1, -1) * qd
