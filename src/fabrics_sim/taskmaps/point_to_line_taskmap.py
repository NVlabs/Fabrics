# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Point-to-line taskmap: projects a point on the robot onto the line defined by
two other frames, outputting the 3D perpendicular-deviation vector.
"""

import torch

from fabrics_sim.taskmaps.maps_base import BaseMap
from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotFrameOriginsTaskMap


class PointToLineTaskMap(BaseMap):
    """Output the 3D perpendicular deviation of a robot point from a line.

    Given FK-computed frame origins :math:`P` (point), :math:`P_a` and
    :math:`P_b` (line endpoints), the line direction is
    :math:`\\hat d = (P_b - P_a)/\\lVert P_b - P_a \\rVert`. The foot of
    perpendicular from :math:`P` onto the line is
    :math:`\\mathrm{foot} = P_a + ((P - P_a)\\cdot\\hat d)\\hat d`, and the
    task-space output is

        v = P - foot

    ``v`` lives in the 2-D plane perpendicular to :math:`\\hat d` by
    construction, so a 3-D isotropic spring on this taskmap only ever produces
    force perpendicular to the line. No 2-D basis selection, no singularity
    when the line aligns with a world axis.

    Output dimension: 3. Target for "sit on the line": ``[0, 0, 0]``.
    """

    def __init__(self, urdf_path, point_frame, line_frame_a, line_frame_b,
                 batch_size, device, fabric_cspace_names=None, eps=1e-8,
                 mimic_info=None, usd_variants=None):
        super().__init__(device)
        self._inner = RobotFrameOriginsTaskMap(
            urdf_path,
            [point_frame, line_frame_a, line_frame_b],
            batch_size, device, fabric_cspace_names=fabric_cspace_names,
            mimic_info=mimic_info, usd_variants=usd_variants)
        self._batch_size = batch_size
        self._eps = eps

    def forward_position(self, q, features):
        # Inner FK: x_flat = concat(P, P_a, P_b) -> (B, 9)
        #          J_flat stacked Jacobians     -> (B, 9, n_q)
        x_flat, J_flat = self._inner.forward_position(q, features)
        B = x_flat.shape[0]
        nq = J_flat.shape[-1]
        x_pts = x_flat.view(B, 3, 3)
        J_pts = J_flat.view(B, 3, 3, nq)

        P   = x_pts[:, 0]
        P_a = x_pts[:, 1]
        P_b = x_pts[:, 2]
        J_p = J_pts[:, 0]
        J_a = J_pts[:, 1]
        J_b = J_pts[:, 2]

        d_vec = P_b - P_a                                       # (B, 3)
        L_sq = (d_vec * d_vec).sum(dim=-1).clamp_min(self._eps * self._eps)
        L = torch.sqrt(L_sq)                                    # (B,)
        d_hat = d_vec / L.unsqueeze(-1)                         # (B, 3)

        diff = P - P_a                                          # (B, 3)
        t = (diff * d_hat).sum(dim=-1)                          # (B,)

        J_diff  = J_p - J_a                                     # (B, 3, n_q)
        J_d_vec = J_b - J_a                                     # (B, 3, n_q)

        # J_d_hat = (I - d_hat d_hat^T) J_d_vec / L
        proj_d_vec = torch.bmm(d_hat.unsqueeze(1), J_d_vec).squeeze(1)  # (B, n_q)
        outer = d_hat.unsqueeze(-1) * proj_d_vec.unsqueeze(1)           # (B, 3, n_q)
        J_d_hat = (J_d_vec - outer) / L.view(-1, 1, 1)

        # J_t = d_hat^T J_diff + diff^T J_d_hat
        J_t = (torch.bmm(d_hat.unsqueeze(1), J_diff).squeeze(1)
               + torch.bmm(diff.unsqueeze(1), J_d_hat).squeeze(1))      # (B, n_q)

        # J_foot = J_a + d_hat (X) J_t + t * J_d_hat
        J_foot = (J_a
                  + d_hat.unsqueeze(-1) * J_t.unsqueeze(1)
                  + t.view(-1, 1, 1) * J_d_hat)

        foot = P_a + t.unsqueeze(-1) * d_hat
        v = P - foot                                            # (B, 3)
        J_v = J_p - J_foot                                      # (B, 3, n_q)

        return v, J_v
