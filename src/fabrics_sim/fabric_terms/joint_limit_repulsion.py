# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.                          
                                                                                                     
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

import os

import torch
import yaml
import time

from fabrics_sim.fabric_terms.fabric_term import BaseFabricTerm

class JointLimitRepulsion(BaseFabricTerm):
    """
    Implements a fabric joint limit repulsion term.
    """
    def __init__(self, is_forcing_policy, params, device, graph_capturable):
        """
        Constructor.
        -----------------------------
        @param is_forcing_policy: indicates whether the acceleration policy
                                  will be forcing (as opposed to geometric).
        """
        super().__init__(is_forcing_policy, params, device, graph_capturable=graph_capturable)

        self._kEpsilon = 1e-6
        # Convert numeric params to tensors so that YAML can supply either
        # scalars or per-joint lists. PyTorch broadcasts (n,) tensors against
        # (B, n) inputs cleanly, so per-joint overrides need no math changes.
        for k in ('metric_scalar', 'max_metric', 'metric_exploder_offset',
                  'soft_relu_gain', 'damping_gain',
                  'velocity_gate_sharpness', 'velocity_gate_offset',
                  'breakaway_distance', 'breakaway_velocity'):
            if k in self.params and not isinstance(self.params[k], torch.Tensor):
                self.params[k] = torch.tensor(self.params[k], device=device,
                                              dtype=torch.float32)
        self._min_x_delta = self.compute_min_x_delta()

        self.ones_like_x = None

    def compute_min_x_delta(self):
        return torch.tensor((self.params['metric_scalar'] / self.params['max_metric'])**0.5,
                            device=self.device)

    def metric_eval(self, x, xd, features):
        """
        Evaluate the metric for this attractor term.
        -----------------------------
        @param x: position
        @param xd: velocity
        @param features: dictionary of features (inputs) to pass to this term.
        @return metric: policy metric
        """
        if self.metric is None:
            self.metric = torch.zeros(x.shape[0], x.shape[1], x.shape[1], requires_grad=False,
                                      device=self.device)
            self.force = torch.zeros(x.shape[0], x.shape[1], requires_grad=False,
                                      device=self.device)
            self.ones_like_x = torch.ones_like(x)
        
        if self.graph_capturable:
            self.metric.zero_().detach_()
            self.force.zero_().detach_()
        else:
            self.metric = torch.zeros_like(self.metric)
            self.force = torch.zeros_like(self.force)

        x_delta = torch.maximum(self._min_x_delta, x - self.params['metric_exploder_offset'])

        base_metric_diag = self.params['metric_scalar'] / x_delta ** 2

        if self.params['velocity_gate']:
            # Smooth velocity gate using tanh. The velocity_gate_offset
            # keeps the gate near 1.0 around xd=0, preventing chatter from
            # the metric dropping to zero at the approach/retreat boundary.
            # gate ≈ 1 when approaching (xd < 0), tapers toward 0 when retreating.
            gate = 0.5 * (torch.tanh(-self.params['velocity_gate_sharpness'] * (xd - self.params['velocity_gate_offset'])) + 1.0)
            # Within breakaway_distance, always full strength
            gate = torch.where(x < self.params['breakaway_distance'],
                               self.ones_like_x, gate)
            if self.graph_capturable:
                self.metric.diagonal(dim1=1, dim2=2).copy_(gate * base_metric_diag)
            else:
                self.metric = torch.diag_embed(gate * base_metric_diag)
        else:
            if self.graph_capturable:
                self.metric.diagonal(dim1=1, dim2=2).copy_(base_metric_diag)
            else:
                self.metric = torch.diag_embed(base_metric_diag)

    def force_eval(self, x, xd, features):
        """
        Evaluate the force for this repulsion term.
        -----------------------------
        @param x: position
        @param xd: velocity
        @param features: features (inputs) to pass to this term.
        @return force: batch bxn tensor of policy forces
        """

        if not self.is_forcing_policy:
            vel_squared = torch.sum(xd*xd, dim=1).unsqueeze(1)
            xdd = vel_squared * self.params['soft_relu_gain'] * self.ones_like_x
        else:
            # If velocity is negative (motion towards limit), then engage damping
            damping_gain = (xd <= 0) * self.params['damping_gain']
            xdd = self.params['soft_relu_gain'] * self.ones_like_x - damping_gain  * xd

        # Convert to force.
        if self.graph_capturable:
            self.force.copy_(-self.metric.diagonal(dim1=1, dim2=2) * xdd)
        else:
            self.force = -self.metric.diagonal(dim1=1, dim2=2) * xdd
