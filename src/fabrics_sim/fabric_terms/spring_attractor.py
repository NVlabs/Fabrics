# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

import torch

from fabrics_sim.fabric_terms.fabric_term import BaseFabricTerm


class SpringAttractor(BaseFabricTerm):
    """Linear-spring (quadratic-potential) attractor on a taskmap.

    Potential     U = 0.5 * stiffness * ||x - target||^2
    Acceleration  a = -stiffness * (x - target) - damping * xd
    Metric        M = mass * I                     (isotropic priority)
    Force         f = -M @ a                       (matches Attractor convention)

    Force grows linearly with displacement (no saturation), making this the
    right shape for constraint-style attractors that must dominate as the
    violation grows.

    Expected ``params`` keys:
        mass      (float): isotropic metric scale.
        stiffness (float): spring constant k.
        damping   (float): velocity damping d.
    """

    def __init__(self, params, device, graph_capturable):
        # Always a forcing policy: a true spring should apply force even when
        # the taskmap velocity happens to be zero.
        super().__init__(is_forcing_policy=True, params=params, device=device,
                         graph_capturable=graph_capturable)
        self._eye = None

    def _ensure_alloc(self, x):
        if self.metric is None:
            B, D = x.shape
            self.metric = torch.zeros(B, D, D, device=self.device,
                                      requires_grad=False)
            self.force = torch.zeros(B, D, device=self.device,
                                     requires_grad=False)
            self._eye = torch.eye(D, device=self.device).unsqueeze(0)

    def metric_eval(self, x, xd, features):
        self._ensure_alloc(x)
        if self.graph_capturable:
            self.metric.zero_().detach_()
        else:
            self.metric = torch.zeros_like(self.metric)

        if features is None:
            return

        if self.graph_capturable:
            # The metric stays diagonal, including per-joint toggle weights.
            diagonal = self._eye.diagonal(dim1=1, dim2=2) * self.params['mass']
            self.metric.diagonal(dim1=1, dim2=2).copy_(self.params['toggle'] * diagonal)
            return

        m_eye = self._eye * self.params['mass']
        self.metric = m_eye.expand_as(self.metric).clone()

        toggle = self.params['toggle']
        if torch.is_tensor(toggle):
            scaled = toggle.unsqueeze(2) * self.metric
        else:
            scaled = toggle * self.metric
        self.metric = scaled

    def force_eval(self, x, xd, features):
        self._ensure_alloc(x)
        if self.graph_capturable:
            self.force.zero_().detach_()
        else:
            self.force = torch.zeros_like(self.force)

        if features is None:
            return

        if x.shape != features.shape:
            raise ValueError(
                f"SpringAttractor dimensionality mismatch: x={tuple(x.shape)} "
                f"vs target={tuple(features.shape)}")

        k = self.params['stiffness']
        d = self.params['damping']
        position_error = x - features
        xdd = -k * position_error - d * xd
        f = -self.metric.diagonal(dim1=1, dim2=2) * xdd
        if self.graph_capturable:
            self.force.copy_(f)
        else:
            self.force = f
