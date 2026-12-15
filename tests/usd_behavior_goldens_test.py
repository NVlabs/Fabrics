"""USD-backed fabric behavior must match the recorded URDF reference."""

import json

import numpy as np
import pytest
import torch

from tests.controller_golden_utils import TIMESTEP, controller_trajectory
from tests.fabric_golden_utils import DEFAULT_DEVICE, initialize_runtime
from tests.usd_behavior_golden_utils import (
    GOLDEN_DIR,
    USD_CORE_ROBOTS,
    assert_behavior_close,
    core_outputs,
    make_core_fabric,
)

# URDF runtime the references were recorded from, before the USD migration.
URDF_REFERENCE_REVISION = "323b33867bd8ef004d38eb8a28548423c0c43de7"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Fabric behavior goldens require CUDA")
@pytest.mark.parametrize("robot", USD_CORE_ROBOTS)
@pytest.mark.parametrize("captured", [False, True])
def test_usd_preserves_recorded_fabric_behavior(robot: str, captured: bool) -> None:
    initialize_runtime(DEFAULT_DEVICE)
    manifest = json.loads((GOLDEN_DIR / "manifest.json").read_text())
    assert manifest["schema_version"] == 1 and manifest["timestep"] == TIMESTEP
    assert manifest["source_format"] == "urdf"
    assert manifest["source_revision"] == URDF_REFERENCE_REVISION
    assert set(manifest["robots"]) == set(USD_CORE_ROBOTS)
    assert manifest["momentum"] is False and manifest["constraints"] == []
    with np.load(GOLDEN_DIR / f"{robot}.npz", allow_pickle=False) as archive:
        expected = dict(archive)
    metadata = manifest["robots"][robot]
    # Every robot was recorded at the manifest's revision under its current self-collision policy.
    assert "source_revision" not in metadata and "collision_rules" not in metadata
    fabric = make_core_fabric(robot, DEFAULT_DEVICE)
    assert fabric.urdf_path.endswith(".usd")
    assert list(fabric.joint_names) == metadata["joint_names"]
    assert list(fabric.collision_sphere_frames) == metadata["collision_sphere_frames"]
    assert [part["name"] for part in fabric.arm_parts] == metadata["arm_names"]
    torch.testing.assert_close(
        torch.as_tensor(fabric.collision_sphere_radii).cpu(),
        torch.tensor(metadata["collision_sphere_radii"]),
    )
    actual = {
        **core_outputs(fabric, expected, captured=captured),
        **controller_trajectory(fabric, captured=captured),
    }
    assert set(actual) == set(expected) - {"q", "qd"}
    for name, value in actual.items():
        assert_behavior_close(name, value, expected[name])


@pytest.mark.parametrize(
    "name", ["metric", "force", "body_points", "palms", "rollout_q", "rollout_qd"]
)
def test_behavior_goldens_reject_missing_output(name: str) -> None:
    with np.load(GOLDEN_DIR / "kuka_allegro.npz", allow_pickle=False) as archive:
        reference = archive[name]
    with pytest.raises(AssertionError):
        assert_behavior_close(name, np.zeros_like(reference), reference)
