# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.                          
                                                                                                     
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

import os
import torch
import time
from fabrics_sim.taskmaps.maps_base import BaseMap

class IdentityMap(BaseMap):
    """
    Implements the identity map.
    """
    constant_jacobian = True

    def __init__(self, device):
        """
        Constructor.
        ------------------------------------------
        @param device: type str that sets the cuda device for the fabric
        """
        super().__init__(device)

        # Allocate for the map's Jacobian so it can be set once and recalled.
        self.jacobian = None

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
            dim = q.shape[1]
            single_jacobian = torch.eye(dim, dim, device=self.device)
            single_jacobian = single_jacobian.reshape((1, dim, dim))
            self.jacobian = single_jacobian.repeat(q.shape[0], 1, 1)

        # Incoming position is immediately mapped to output position because this map
        # is the identity.
        return (q, self.jacobian)

    def pullback_metric(self, leaf_metric, jac):
        return leaf_metric  # identity Jacobian: Jᵀ M J == M

    def pullback_force(self, leaf_force, jac):
        return leaf_force  # identity Jacobian: Jᵀ f == f

    def pullback_metric_into(
        self, acc: torch.Tensor, leaf_metric: torch.Tensor, jac: torch.Tensor
    ) -> None:
        acc.add_(leaf_metric)

    def pullback_force_into(
        self, acc: torch.Tensor, leaf_force: torch.Tensor, jac: torch.Tensor
    ) -> None:
        acc.add_(leaf_force)

    def map_velocity(self, qd: torch.Tensor, jac: torch.Tensor) -> torch.Tensor:
        return qd
