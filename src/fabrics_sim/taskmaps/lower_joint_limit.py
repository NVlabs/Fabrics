# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Implements a joint lower limit map.

Output is divided by each joint's range ``(upper - lower)`` so x lives in
[0, 1] over the valid joint range and the Jacobian is ``+diag(1/range)``.
See UpperJointLimitMap for the rationale.
"""

import torch
from fabrics_sim.taskmaps.diagonal_jacobian_map import DiagonalJacobianMap


class LowerJointLimitMap(DiagonalJacobianMap):
    constant_jacobian = True

    def __init__(self, lower_joint_limits, upper_joint_limits, batch_size, device):
        """
        @param lower_joint_limits: list of per-joint lower limits.
        @param upper_joint_limits: list of per-joint upper limits (required —
            used to compute each joint's range for normalization).
        @param batch_size: int, size of batch.
        @param device: cuda device string.
        """
        super().__init__(device)

        self.lower_joint_limits = lower_joint_limits
        self.upper_joint_limits = upper_joint_limits
        self.lower_joint_limits_batch = None
        self.batch_size = batch_size

        self.init_limits()

    def init_limits(self):
        if self.lower_joint_limits_batch is None:
            num_joints = len(self.lower_joint_limits)
            self.lower_joint_limits_batch =\
                torch.zeros(self.batch_size, num_joints, device=self.device)
            with torch.no_grad():
                for i in range(num_joints):
                    self.lower_joint_limits_batch[:, i] = self.lower_joint_limits[i]

                self.joint_range = torch.tensor(
                    [u - l for u, l in zip(self.upper_joint_limits,
                                           self.lower_joint_limits)],
                    device=self.device)
                inv_range = 1.0 / self.joint_range
                self.inv_range_batch = inv_range.unsqueeze(0).repeat(
                    self.batch_size, 1)
                self.jac_diag = inv_range  # Jacobian diagonal (+1/range)
                single_jacobian = torch.diag(self.jac_diag).reshape(
                    (1, num_joints, num_joints))
                self.jacobian = single_jacobian.repeat(self.batch_size, 1, 1)

    def forward_position(self, q, features):
        x = (q - self.lower_joint_limits_batch) * self.inv_range_batch
        return (x, self.jacobian)
