"""Initial articulation poses honor authored units and nonzero joint limits."""

import math

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from fabrics_sim.visualization.usd_initial_state import initial_joint_positions_from_stage


def test_initial_pose_uses_authored_state_and_limits() -> None:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/robot")
    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/robot/hinge")
    hinge.CreateLowerLimitAttr(20.0)
    hinge.CreateUpperLimitAttr(90.0)
    assert initial_joint_positions_from_stage(stage, "/robot")["^hinge$"] == pytest.approx(
        math.radians(20)
    )
    hinge.GetPrim().CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float).Set(
        45.0
    )
    assert initial_joint_positions_from_stage(stage, "/robot")["^hinge$"] == pytest.approx(
        math.pi / 4
    )
    assert initial_joint_positions_from_stage(stage, "/robot", {"hinge": 0.7})["^hinge$"] == 0.7
    hinge.CreateJointEnabledAttr(False)
    assert initial_joint_positions_from_stage(stage, "/robot") == {}


def test_invalid_authored_limits_fail_before_sim_reset() -> None:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/robot")
    joint = UsdPhysics.PrismaticJoint.Define(stage, "/robot/slide")
    joint.CreateLowerLimitAttr(2.0)
    joint.CreateUpperLimitAttr(1.0)
    with pytest.raises(ValueError, match="Invalid USD joint limits"):
        initial_joint_positions_from_stage(stage, "/robot")
