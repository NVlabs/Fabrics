# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.


"""
Implements a base energy class.
"""

import torch
from abc import ABC, abstractmethod

class Energy(torch.nn.Module):
    def __init__(self, device):
        """
        Initializes the base energy class.
        -----------------------------
        """

        super().__init__()

        self.device = device
        self.params = None
        self._scale = 1.0

    def scale(self, scalar):
        """Multiplicatively scales the energy's metric and force. Returns self for chaining."""
        self._scale = float(scalar) * self._scale
        if getattr(self, 'metric', None) is not None:
            self.metric.mul_(float(scalar))
        if getattr(self, 'force', None) is not None:
            self.force.mul_(float(scalar))
        return self

    @abstractmethod
    def energy_eval(self, x, xd):
        """
        Calculates the energy metric, acceleration, and energy scalar
        as a function of state.
        -----------------------------
        :param x: leaf space position
        :param xd: leaf space velocity
        :return M: metric
        :return force: force
        :return energy: scalar energy in this space
        """

    def forward(self, x, xd):

        return self.energy_eval(x, xd)

