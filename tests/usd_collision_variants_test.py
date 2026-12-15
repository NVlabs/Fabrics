"""Collision cooking choices must leave authored robot dynamics unchanged."""

from pathlib import Path

import pytest
import yaml
from pxr import Usd, UsdGeom, UsdPhysics

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.prod.import_usd import _open_stage_with_session_variants
from fabrics_sim.utils.path_utils import get_robot_usd_path

ASSETS = (
    ("franka_sim", "franka"),
    ("kuka_allegro_sim", "kuka_allegro"),
    ("rizon4s_sharpa", "rizon4s_sharpa"),
    ("droid_sim", "droid"),
)


def test_kinematics_overrides_preserve_shared_variant_selections() -> None:
    with pytest.raises(ValueError, match="has no Physics variant"):
        GlobalFabric(
            "franka.yaml",
            1,
            "cpu",
            1 / 60,
            robot_config_overrides={
                "usd_variants": {"Physics": "typo"},
                "kinematics_usd_variants": {"baseFixture": "fixed"},
            },
        )


def test_construction_overrides_preserve_configured_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fabrics_sim.utils.path_utils import get_robot_config_path

    with open(get_robot_config_path("franka.yaml"), encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    config["robot"]["usd_variants"] = {"Physics": "typo"}
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr("fabrics_sim.fabrics.global_fabric.get_robot_config_path", lambda _: path)
    with pytest.raises(ValueError, match="has no Physics variant"):
        GlobalFabric(
            "robot.yaml",
            1,
            "cpu",
            1 / 60,
            robot_config_overrides={"usd_variants": {"baseFixture": "fixed"}},
        )


def _physics_signature(stage: Usd.Stage) -> dict[str, dict[str, str]]:
    return {
        str(prim.GetPath()): {
            attr.GetName(): str(attr.Get())
            for attr in prim.GetAttributes()
            if attr.GetName().startswith(("physics:", "drive:", "physxJoint:"))
        }
        for prim in stage.Traverse()
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.IsA(UsdPhysics.Joint)
    }


@pytest.mark.parametrize("directory,robot", ASSETS)
@pytest.mark.parametrize("approximation", ("authored", "convexHull", "convexDecomposition"))
@pytest.mark.parametrize("profile", ("physics", "fabric", "rl"))
def test_mesh_approximation_preserves_dynamics(
    directory: str, robot: str, approximation: str, profile: str
) -> None:
    path = get_robot_usd_path(robot, directory, robot + "_" + profile)
    baseline = _open_stage_with_session_variants(path)
    stage = _open_stage_with_session_variants(path, {"collisionApproximation": approximation})
    assert _physics_signature(stage) == _physics_signature(baseline)
    expected_colliders = {
        str(prim.GetPath())
        for prim in Usd.PrimRange.Stage(baseline, Usd.TraverseInstanceProxies())
        if prim.HasAPI(UsdPhysics.CollisionAPI)
    }
    colliders = {
        str(prim.GetPath()): prim
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
        if prim.HasAPI(UsdPhysics.CollisionAPI)
    }
    assert colliders.keys() == expected_colliders
    for path, prim in colliders.items():
        original = baseline.GetPrimAtPath(path)
        assert (
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            == UsdPhysics.CollisionAPI(original).GetCollisionEnabledAttr().Get()
        )
        if not prim.IsA(UsdGeom.Mesh):
            assert prim.GetTypeName() == original.GetTypeName()
            continue
        expected = approximation
        if approximation == "authored":
            expected = UsdPhysics.MeshCollisionAPI(original).GetApproximationAttr().Get()
            assert prim.IsInstanceProxy() == original.IsInstanceProxy()
        assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == expected
