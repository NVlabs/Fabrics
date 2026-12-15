# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.                          
                                                                                                     
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

import os
import torch
import time
from fabrics_sim.taskmaps.maps_base import BaseMap

class SliceMap(BaseMap):
    """
    Implements subselecting dimensions of the input map.
    """
    constant_jacobian = True

    def __init__(self, indices, device):
        """
        Constructor.
        ------------------------------------------
        @param indices: list of indices that will be sliced out to construct new map
        @param device: type str that sets the cuda device for the fabric
        """
        super().__init__(device)

        # Allocate for the map's Jacobian so it can be set once and recalled.
        self.indices = torch.tensor(indices, device=self.device)
        self.jacobian = None
        self._metric_flat_idx = None
        self._metric_flat_idx_n = None
        self._force_idx = None

    def forward_position(self, q, features):
        """
        Evaluates the identity map and its Jacobian given the input position.
        ------------------------------------------
        @param q: batch position, a bxn tensor 
        @return q: batch position, a bxn tensor 
        @return self.jacobian: batch jacobian, a bxnxn tensor
        """
        # If Jacobian (which is fixed) has not yet been calculated, then calculate once
        # and save result for subsequent calls.
        # If batch size of Jacobian does not equal that of incoming state, then rebuild
        # the Jacobian.
        if self.jacobian is None or self.jacobian.shape[0] != q.shape[0]:
            num_cols = q.shape[1]
            num_rows = len(self.indices)
            single_jacobian = torch.zeros(num_rows, num_cols, device=self.device)
            single_jacobian[range(num_rows), self.indices] = 1.
            single_jacobian = single_jacobian.reshape((1, num_rows, num_cols))
            self.jacobian = single_jacobian.repeat(q.shape[0], 1, 1)

        # Incoming position is immediately mapped to output position because this map
        # is the identity.

        x = q[:, self.indices]

        return (x, self.jacobian)

    def _pullback_indices(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize negative slice indices for scatter operations once per root size."""
        if self._metric_flat_idx is None or self._metric_flat_idx_n != n:
            idx = torch.where(self.indices < 0, self.indices + n, self.indices)
            self._force_idx = idx
            self._metric_flat_idx = (idx.view(-1, 1) * n + idx.view(1, -1)).reshape(-1)
            self._metric_flat_idx_n = n
        return self._force_idx, self._metric_flat_idx

    # The Jacobian is a 0/1 selection matrix, so the pullbacks are scatters of
    # the leaf block into the root — no matmuls.
    def pullback_metric(self, leaf_metric: torch.Tensor, jac: torch.Tensor) -> torch.Tensor:
        root = leaf_metric.new_zeros(leaf_metric.shape[0], jac.shape[2], jac.shape[2])
        self.pullback_metric_into(root, leaf_metric, jac)
        return root

    def pullback_force(self, leaf_force: torch.Tensor, jac: torch.Tensor) -> torch.Tensor:
        root = leaf_force.new_zeros(leaf_force.shape[0], jac.shape[2])
        self.pullback_force_into(root, leaf_force, jac)
        return root

    def pullback_metric_into(
        self, acc: torch.Tensor, leaf_metric: torch.Tensor, jac: torch.Tensor
    ) -> None:
        b, d, _ = leaf_metric.shape
        n = acc.shape[1]
        _, metric_indices = self._pullback_indices(n)
        acc.view(b, n * n).index_add_(1, metric_indices, leaf_metric.reshape(b, d * d))

    def pullback_force_into(
        self, acc: torch.Tensor, leaf_force: torch.Tensor, jac: torch.Tensor
    ) -> None:
        force_indices, _ = self._pullback_indices(acc.shape[1])
        acc.index_add_(1, force_indices, leaf_force)

    def map_velocity(self, qd: torch.Tensor, jac: torch.Tensor) -> torch.Tensor:
        return qd[:, self.indices]
