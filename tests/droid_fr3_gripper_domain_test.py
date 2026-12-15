"""The droid_fr3 gripper reaches both ends of its joint range under position targets.

droid_fr3_fabric_params.yaml lowers the joint-limit max_metric of the Robotiq master slot so the
gripper can close at all. The weakened limit response only guarantees position targets inside the
master's range, so the two in-range endpoints are the contract pinned here.
"""

import pytest
import torch

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.integrator.integrators import DisplacementIntegrator
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel
from tests.fabric_golden_utils import (
    DEFAULT_DEVICE,
    DEFAULT_TIMESTEP,
    _make_targets,
    initialize_runtime,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="fabrics run on CUDA")

BATCH_SIZE = 2
NUM_STEPS = 600
SETTLE_TOL_RAD = 2.0e-3
# The attractor settles onto a limit with a float32 residue of about 1e-6 rad.
RANGE_TOL_RAD = 1.0e-5


@pytest.mark.parametrize(
    ("start_rad", "target_rad"),
    [pytest.param(0.0, 0.8, id="closed"), pytest.param(0.8, 0.0, id="open")],
)
def test_master_settles_at_each_in_range_endpoint(start_rad: float, target_rad: float) -> None:
    """The lowered max_metric on the master slot only guarantees in-range position targets."""
    initialize_runtime(DEFAULT_DEVICE)
    fabric = GlobalFabric(
        "droid_fr3.yaml", BATCH_SIZE, DEFAULT_DEVICE, DEFAULT_TIMESTEP, graph_capturable=True
    )
    world = WorldMeshesModel(BATCH_SIZE, 1, DEFAULT_DEVICE, world_filename=None)
    ids, indicator, transforms, velocities = world.get_object_ids()
    master = fabric.joint_names.index("robotiq_finger_joint")
    q = fabric.default_config.clone()
    q[:, master] = start_rad
    qd = torch.zeros_like(q)
    qdd = torch.zeros_like(q)
    # The arm holds its config home through its palm pose while only the gripper target moves.
    fabric.set_action_mode("arm_pose_other_cspace_pos")
    targets = _make_targets(fabric, q)
    targets["gripper_cspace"].fill_(target_rad)
    integrator = DisplacementIntegrator(fabric)
    weights = fabric.create_sphere_repulsion_weights()
    samples = []
    for _ in range(NUM_STEPS):
        fabric.set_features(
            targets, q, qd, ids, indicator, transforms, velocities, sphere_repulsion_weights=weights
        )
        q, qd, qdd = integrator.step(q, qd, qdd, DEFAULT_TIMESTEP)
        samples.append(q[:, master].detach().clone())
    trajectory = torch.stack(samples)
    assert torch.isfinite(trajectory).all()
    lower = fabric.lower_joint_limits()[master].item()
    upper = fabric.upper_joint_limits()[master].item()
    assert trajectory.min().item() >= lower - RANGE_TOL_RAD, trajectory.min().item()
    assert trajectory.max().item() <= upper + RANGE_TOL_RAD, trajectory.max().item()
    final_error_rad = (trajectory[-1] - target_rad).abs().max().item()
    assert final_error_rad <= SETTLE_TOL_RAD, trajectory[-1].tolist()
