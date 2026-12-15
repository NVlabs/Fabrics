"""Compare USD kinematics with independent URDF inputs at seeded random states."""

import pytest
import torch
import warp as wp

from fabrics_sim.prod.kinematics import Kinematics
from fabrics_sim.utils.path_utils import get_robot_urdf_path
from fabrics_sim.utils.utils import initialize_warp
from tests.usd_source_of_truth_test import (
    _fabric_params,
    _required_task_frames,
    _robot_config,
    _usd_path,
)

LEGACY_MODELS = {
    "franka": "franka_with_spheres",
    "rizon4s_sharpa": "rizon4s_sharpa_spheres",
    "droid": "droid_robotiq",
    "kuka_allegro": "kuka_allegro",
}


@pytest.mark.parametrize("robot", LEGACY_MODELS)
def test_task_frame_fk_jacobians_and_velocities_match_urdf(robot: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for kinematic parity")
    initialize_warp("0")
    config = _robot_config(robot)
    batch = 32
    legacy = Kinematics(
        get_robot_urdf_path(robot, robot, LEGACY_MODELS[robot]), batch, device="cuda:0"
    )
    usd = Kinematics(_usd_path(config), batch, device="cuda:0")
    joint_names = legacy.urdf_info.cspace_names
    assert set(usd.urdf_info.cspace_names) == set(joint_names)
    frames = sorted(_required_task_frames(config, _fabric_params(config)))
    generator = torch.Generator(device="cuda:0").manual_seed(8731)
    q = 0.6 * torch.rand((batch, len(joint_names)), generator=generator, device="cuda:0") - 0.3
    qd = torch.rand(q.shape, generator=generator, device="cuda:0") - 0.5
    results = []
    for kin in (legacy, usd):
        order = [joint_names.index(name) for name in kin.urdf_info.cspace_names]
        kin.eval(
            wp.from_torch(q[:, order].contiguous()),
            wp.from_torch(qd[:, order].contiguous()),
            jacobians=True,
        )
        link_indices = [kin.link_index_map[name] for name in frames]
        joint_indices = [kin.urdf_info.cspace_names.index(name) for name in joint_names]
        results.append(
            (
                kin.batch_link_transforms_torch[:, link_indices].clone(),
                kin.batch_link_jacobians_torch[:, link_indices][:, :, joint_indices].clone(),
                kin.batch_link_spatial_velocities_torch[:, link_indices].clone(),
                kin.batch_joint_axes_torch[:, joint_indices].clone(),
            )
        )
    old, new = results
    torch.testing.assert_close(new[0][..., :3], old[0][..., :3], atol=2e-5, rtol=2e-5)
    quat_dot = (new[0][..., 3:] * old[0][..., 3:]).sum(dim=-1).abs()
    torch.testing.assert_close(quat_dot, torch.ones_like(quat_dot), atol=2e-5, rtol=2e-5)
    for actual, expected in zip(new[1:], old[1:], strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
