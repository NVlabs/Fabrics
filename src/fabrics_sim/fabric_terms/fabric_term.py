# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.                          
                                                                                                     
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Implements a base fabrics component class.
"""

import torch
from abc import ABC, abstractmethod

class BaseFabricTerm(torch.nn.Module):
    def __init__(self, is_forcing_policy, params, device, graph_capturable):
        """
        Initializes the base fabric class.
        -----------------------------
        """
        super().__init__()

        self.device = device
        self.params = params
        self.graph_capturable = graph_capturable
        # Immediately enable this fabric term by toggling to 1.
        self.params["toggle"] = 1.
        self._is_forcing_policy = is_forcing_policy

        # Allocate for metric that can be used to calculate force
        self.metric = None
        self.force = None

    @property
    def is_forcing_policy(self):
        return self._is_forcing_policy

    def set_param_value(self, param_name, param_value):
        """
        Sets a new value for a particular parameter.
        -----------------------------
        :param param_name: str, name of the parameter
        :param xd: float(s) or bool, value(s) of the parameter
        """

        self.params[param_name] = param_value

    @property
    def has_speed_control(self):
        """True if this term enforces a velocity cap. False for every term but a
        forcing attractor with speed control enabled."""
        return False

    def set_timestep(self, timestep):
        """Tell this term the integration step it will be evaluated at.

        No-op by default; only a term that reasons about the next step needs it,
        such as the attractor's velocity cap, which clamps the velocity one step
        ahead. Declared here so the fabric-level sweep can call it on every term
        unconditionally.

        Args:
            timestep: integration step in seconds.
        """

    def rescale_velocity_max(self, factor):
        """Scale this term's velocity cap for decimated integration.

        No-op by default; only speed-controlled terms carry a cap. Declared here
        so the fabric-level sweep can call it on every term unconditionally.

        Args:
            factor: positive scale (typically the integration decimation).
        """

    @abstractmethod
    def metric_eval(self, x, xd, features):
        """
        Calculates the metric (aka mass) based on state.
        -----------------------------
        :param x: leaf space position
        :param xd: leaf space velocity
        :return metric: policy metric
        """

    @abstractmethod
    def force_eval(self, x, xd, features):
        """
        Calculates the policy force based on state.
        -----------------------------
        :param x: leaf space position
        :param xd: leaf space velocity
        :return force: leaf space force
        """

    def forward(self, x, xd, features):
        """
        Calculates the fabric metric and force.
        -----------------------------
        :param x: leaf space position
        :param xd: leaf space velocity
        :return M: leaf space metric
        :return force: leaf space force
        """

        self.metric_eval(x, xd, features)
        self.force_eval(x, xd, features)

        return [self.metric, self.force]
