# Copyright (c) 2022 NVIDIA CORPORATION.  All rights reserved.
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

import torch

import warp as wp
from fabrics_sim.utils.path_utils import get_urdf_path
from fabrics_sim.prod.import_urdf import parse_urdf_annotated as parse_urdf
from fabrics_sim.prod.kinematics import Kinematics


def load_franka(batch_size, device, verbose):
    urdf_path = get_urdf_path("franka", "franka_with_right_gripper.urdf")
    builder = wp.sim.ModelBuilder()
    link_index_map, cspace2link, cspace_joint_limits = parse_urdf(
            urdf_path, builder, wp.transform_identity(),
            include_collisions=False, verbose=verbose)
    model = builder.finalize(device)

    jacobians_needed = []
    kinematics = Kinematics(batch_size, model, link_index_map, cspace2link, cspace_joint_limits,
            jacobians_needed)
    if verbose:
        print("cspace2link:", cspace2link)
    home_config = [0.00, -1.3, 0.00, -2.87, 0.00, 2.00, 0.75]
    home_q = torch.tensor(home_config, requires_grad=False, device=device, dtype=torch.float)
    batch_cspace_q = wp.torch.from_torch(home_q.repeat([batch_size, 1]))
    return kinematics, batch_cspace_q


