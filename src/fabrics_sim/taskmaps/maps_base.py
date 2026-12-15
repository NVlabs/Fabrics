# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.                          
                                                                                                     
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Implements a base map class.
"""

import torch
from abc import ABC, abstractmethod

class BaseMap(torch.nn.Module):
    # True for maps whose Jacobian is state-independent: curvature is zero and
    # the fabric skips the perturbed finite-difference eval entirely.
    constant_jacobian = False

    def __init__(self, device):
        """
        Initializes the base map class.
        -----------------------------
        @param device: type str that sets the cuda device for the fabric
        """
        super().__init__()
        self.device = device

    @abstractmethod
    def forward_position(self, q, features):
        """
        Calculates the leaf space position
        -----------------------------
        :param q: root position
        :return x: leaf position
        """

    def forward(self, q, features):
        return self.forward_position(q, features)

    def forward_kinematics(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        features: torch.Tensor | None,
        q_eps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return position, Jacobian and the acceleration at zero joint acceleration."""
        if self.constant_jacobian:
            x, jac = self(q, features)
            return x, jac, None
        eps = 1e-5
        if q_eps is None:
            q_eps = q + eps * qd
        # Leave any last-evaluation caches at the actual state, not the perturbation.
        _, jac_eps = self(q_eps, features)
        x, jac = self(q, features)
        curvature = torch.bmm((1.0 / eps) * (jac_eps - jac), qd.unsqueeze(2)).squeeze(2)
        return x, jac, curvature

    def pullback_metric(self, leaf_metric, jac):
        """Jᵀ M J. Override for trivial Jacobians (e.g. identity) to skip the matmuls."""
        return torch.bmm(torch.bmm(jac.transpose(1, 2), leaf_metric), jac)

    def pullback_force(self, leaf_force, jac):
        """Jᵀ f, with leaf_force (B, d) -> (B, n)."""
        return torch.bmm(jac.transpose(1, 2), leaf_force.unsqueeze(2)).squeeze(2)

    def map_velocity(self, qd: torch.Tensor, jac: torch.Tensor) -> torch.Tensor:
        """xd = J qd. Override for trivial Jacobians to skip the matvec."""
        return torch.bmm(jac, qd.unsqueeze(2)).squeeze(2)

    def pullback_metric_into(
        self, acc: torch.Tensor, leaf_metric: torch.Tensor, jac: torch.Tensor
    ) -> None:
        """Accumulate Jᵀ M J into acc (B, n, n) in place."""
        acc.add_(self.pullback_metric(leaf_metric, jac))

    def pullback_force_into(
        self, acc: torch.Tensor, leaf_force: torch.Tensor, jac: torch.Tensor
    ) -> None:
        """Accumulate Jᵀ f into acc (B, n) in place."""
        acc.add_(self.pullback_force(leaf_force, jac))
