"""URDF <dynamics> gains reach the converted USD drives.

The importer authors angular damping in the URDF's rad-native units onto a
stage that is degree-native for angles, and authors no drive stiffness at all,
so a robot relying on the raw import gets a drive 57.3x over-damped with zero
stiffness -- it cannot hold pose, and nothing reports it.
"""

import math
import os
import sys

import pytest
from pxr import Usd, UsdPhysics

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
)

from urdf_to_usd import apply_urdf_drive_gains  # noqa: E402

_URDF = """<?xml version="1.0"?>
<robot name="probe">
  <link name="base_link"/>
  <link name="link1"/>
  <joint name="{name}" type="{joint_type}">
    <parent link="base_link"/>
    <child link="link1"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.0" upper="1.0" effort="10.0" velocity="2.0"/>
    <dynamics damping="0.5" friction="0" stiffness="12.3"/>
  </joint>
</robot>
"""

_DEG_PER_RAD = 180.0 / math.pi


def _urdf(tmp_path, name: str = "joint1", joint_type: str = "revolute") -> str:
    path = tmp_path / f"{name}_{joint_type}.urdf"
    path.write_text(_URDF.format(name=name, joint_type=joint_type))
    return str(path)


def _stage_with_joint(prim_type: str, name: str = "joint1") -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim(f"/robot/joints/{name}", prim_type)
    return stage


def test_revolute_gains_are_converted_to_per_degree(tmp_path):
    stage = _stage_with_joint("PhysicsRevoluteJoint")
    assert apply_urdf_drive_gains(stage, _urdf(tmp_path)) == 1

    drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath("/robot/joints/joint1"), "angular")
    assert drive.GetStiffnessAttr().Get() == pytest.approx(12.3 / _DEG_PER_RAD)
    assert drive.GetDampingAttr().Get() == pytest.approx(0.5 / _DEG_PER_RAD)
    assert drive.GetTypeAttr().Get() == "force"


def test_prismatic_gains_stay_in_si(tmp_path):
    stage = _stage_with_joint("PhysicsPrismaticJoint")
    assert apply_urdf_drive_gains(stage, _urdf(tmp_path, joint_type="prismatic")) == 1

    drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath("/robot/joints/joint1"), "linear")
    assert drive.GetStiffnessAttr().Get() == pytest.approx(12.3)
    assert drive.GetDampingAttr().Get() == pytest.approx(0.5)


def test_missing_usd_joint_raises(tmp_path):
    # A URDF joint carrying gains with no counterpart in the converted stage
    # means the conversion dropped it; applying nothing would be silent drift.
    stage = _stage_with_joint("PhysicsRevoluteJoint", name="other_joint")
    with pytest.raises(RuntimeError, match="joint1"):
        apply_urdf_drive_gains(stage, _urdf(tmp_path))


def test_urdf_without_dynamics_patches_nothing(tmp_path):
    path = tmp_path / "bare.urdf"
    path.write_text('<?xml version="1.0"?><robot name="bare"><link name="base_link"/></robot>')
    assert apply_urdf_drive_gains(_stage_with_joint("PhysicsRevoluteJoint"), str(path)) == 0
