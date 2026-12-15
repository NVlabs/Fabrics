"""Shared deterministic states and live controller trajectories for golden tests."""

import numpy as np
import torch

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.integrator.integrators import DisplacementIntegrator
from fabrics_sim.utils.utils import capture_fabric
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel

TIMESTEP = 1 / 60


def state_probes(fabric: GlobalFabric) -> dict[str, np.ndarray]:
    generator = torch.Generator().manual_seed(478)
    default = fabric.default_config.cpu()
    low, high = fabric.lower_joint_limits().cpu(), fabric.upper_joint_limits().cpu()
    margin = 0.05 * (high - low)
    q = default + 0.08 * torch.randn(3, fabric.batch_size, fabric.num_joints, generator=generator)
    q = q.clamp(low + margin, high - margin)
    qd = 0.3 * torch.randn(q.shape, generator=generator)
    qd[0].zero_()
    return {"q": q.numpy(), "qd": qd.numpy()}


def joint_targets(fabric: GlobalFabric, q: torch.Tensor) -> dict[str, torch.Tensor]:
    targets = {
        part["name"] + "_cspace": q[:, part["joint_indices"]].clone() for part in fabric.body_parts
    }
    for part in fabric.arm_parts:
        targets[part["name"] + "_pose"] = (
            fabric.get_palm_pose(q, "euler_zyx", arm_name=part["name"]).detach().clone()
        )
    targets["torque"] = torch.zeros_like(q)
    return targets


def controller_trajectory(fabric: GlobalFabric, *, captured: bool) -> dict[str, np.ndarray]:
    """Advance live state and changing joint targets for twelve integration steps."""
    device = fabric.device
    fabric.set_action_mode("cspace_pos")
    q = fabric.default_config.clone()
    qd = torch.zeros_like(q)
    qdd = torch.zeros_like(q)
    target_step = (0.001 * torch.sin(torch.arange(fabric.num_joints, dtype=torch.float32))).to(
        device
    )
    targets = joint_targets(fabric, q)
    world = WorldMeshesModel(fabric.batch_size, 1, device, world_filename=None)
    ids, indicators, transforms, velocities = world.get_object_ids()
    common = {
        "batched_cspace_position": q,
        "batched_cspace_velocity": qd,
        "object_ids": ids,
        "object_indicator": indicators,
        "object_transforms": transforms,
        "object_velocities": velocities,
        "sphere_repulsion_weights": fabric.create_sphere_repulsion_weights(),
    }
    integrator = DisplacementIntegrator(fabric)
    if captured:
        graph, q_new, qd_new, qdd_new = capture_fabric(
            fabric,
            q,
            qd,
            qdd,
            TIMESTEP,
            integrator,
            {"targets": targets, "common_inputs": common},
            device,
        )
    positions, speeds = [], []
    for _ in range(12):
        for part in fabric.body_parts:
            targets[part["name"] + "_cspace"].add_(target_step[part["joint_indices"]])
        if captured:
            graph.replay()
        else:
            fabric.set_features(targets, **common)
            q_new, qd_new, qdd_new = integrator.step(q, qd, qdd, TIMESTEP)
        q.copy_(q_new)
        qd.copy_(qd_new)
        qdd.copy_(qdd_new)
        positions.append(q.detach().cpu().clone())
        speeds.append(qd.detach().cpu().clone())
    return {"rollout_q": torch.stack(positions).numpy(), "rollout_qd": torch.stack(speeds).numpy()}
