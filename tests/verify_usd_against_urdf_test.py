"""The USD verifier compares each joint's limits in that joint's own units.

The importer authors revolute limits in degrees and prismatic limits in the
stage's linear unit, while the URDF states radians and meters. Applying the
degrees-to-radians conversion to a prismatic limit would compare a converted
length against a distance — a silent pass on a wrong limit, or a spurious
failure on a correct one, in the pipeline's own safety gate.
"""

import math
import os
import sys

from pxr import Sdf, Usd

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
)

from verify_usd_against_urdf import load_urdf, verify  # noqa: E402

_URDF_TEMPLATE = """<?xml version="1.0"?>
<robot name="stub">
  <link name="base"/>
  <link name="child"/>
  <joint name="j0" type="{joint_type}">
    <parent link="base"/>
    <child link="child"/>
    {limit}
  </joint>
</robot>
"""

_LIMIT = '<limit lower="-1.5" upper="0.5"/>'


def _write_urdf(tmp_path, joint_type: str, limit: str = _LIMIT) -> str:
    path = tmp_path / f"{joint_type}.urdf"
    path.write_text(_URDF_TEMPLATE.format(joint_type=joint_type, limit=limit))
    return str(path)


def _write_usd_with_joint(tmp_path, prim_type: str, lo: float, hi: float) -> str:
    path = str(tmp_path / "robot.usda")
    stage = Usd.Stage.CreateNew(path)
    joint = stage.DefinePrim("/robot/joints/j0", prim_type)
    joint.CreateAttribute("physics:lowerLimit", Sdf.ValueTypeNames.Float).Set(lo)
    joint.CreateAttribute("physics:upperLimit", Sdf.ValueTypeNames.Float).Set(hi)
    stage.Save()
    return path


def test_revolute_joint_limits_are_collected(tmp_path):
    joints = load_urdf(_write_urdf(tmp_path, "revolute"))["joints"]
    assert joints == {"j0": {"type": "revolute", "lo": -1.5, "hi": 0.5}}


def test_prismatic_joint_limits_are_collected(tmp_path):
    joints = load_urdf(_write_urdf(tmp_path, "prismatic"))["joints"]
    assert joints == {"j0": {"type": "prismatic", "lo": -1.5, "hi": 0.5}}


def test_fixed_joint_is_skipped(tmp_path):
    joints = load_urdf(_write_urdf(tmp_path, "fixed", limit=""))["joints"]
    assert joints == {}


def test_revolute_limits_verified_in_degrees(tmp_path):
    urdf_path = _write_urdf(tmp_path, "revolute")
    usd_path = _write_usd_with_joint(
        tmp_path, "PhysicsRevoluteJoint", math.degrees(-1.5), math.degrees(0.5)
    )
    assert verify(usd_path, urdf_path, load_urdf(urdf_path)) == []


def test_prismatic_limits_verified_in_meters(tmp_path):
    urdf_path = _write_urdf(tmp_path, "prismatic")
    usd_path = _write_usd_with_joint(tmp_path, "PhysicsPrismaticJoint", -1.5, 0.5)
    assert verify(usd_path, urdf_path, load_urdf(urdf_path)) == []


def test_prismatic_limits_are_not_degree_converted(tmp_path):
    # A prismatic limit authored as if it were degrees must fail, not pass:
    # the old angular check would have accepted exactly this wrong value.
    urdf_path = _write_urdf(tmp_path, "prismatic")
    usd_path = _write_usd_with_joint(
        tmp_path, "PhysicsPrismaticJoint", math.degrees(-1.5), math.degrees(0.5)
    )
    errors = verify(usd_path, urdf_path, load_urdf(urdf_path))
    assert len(errors) == 1 and "j0" in errors[0]


def test_wrong_prismatic_limit_is_an_error(tmp_path):
    urdf_path = _write_urdf(tmp_path, "prismatic")
    usd_path = _write_usd_with_joint(tmp_path, "PhysicsPrismaticJoint", -1.5, 0.7)
    errors = verify(usd_path, urdf_path, load_urdf(urdf_path))
    assert len(errors) == 1 and "j0" in errors[0]


_URDF_WITH_SPHERE_COLLIDER = """<?xml version="1.0"?>
<robot name="stub">
  <link name="chassis">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.1" iyy="0.1" izz="0.1" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <collision name="wheel_sphere_0">
      <origin xyz="0.1 0.1 0" rpy="0 0 0"/>
      <geometry><sphere radius="0.05"/></geometry>
    </collision>
  </link>
</robot>
"""


def _write_usd_with_sphere_collider(tmp_path, collider_type: str) -> str:
    from pxr import Gf, UsdGeom, UsdPhysics

    path = str(tmp_path / "chassis.usda")
    stage = Usd.Stage.CreateNew(path)
    body = UsdGeom.Xform.Define(stage, "/robot/chassis").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    mass = UsdPhysics.MassAPI.Apply(body)
    mass.CreateMassAttr(1.0)
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1, 0.1, 0.1))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
    collider = stage.DefinePrim("/robot/chassis/wheel_sphere_0", collider_type)
    UsdPhysics.CollisionAPI.Apply(collider)
    stage.Save()
    return path


def test_primitive_collider_counts_as_collision_geometry(tmp_path):
    # A URDF <sphere> collision imports as a UsdGeom.Sphere, not a Mesh; the
    # a physics asset's delta-authored wheel spheres must not read as dropped geometry.
    urdf_path = tmp_path / "chassis.urdf"
    urdf_path.write_text(_URDF_WITH_SPHERE_COLLIDER)
    usd_path = _write_usd_with_sphere_collider(tmp_path, "Sphere")

    errors = verify(usd_path, str(urdf_path), load_urdf(str(urdf_path)))

    assert not [e for e in errors if "collision" in e], errors


def test_non_geometric_collision_prim_is_not_counted(tmp_path):
    urdf_path = tmp_path / "chassis.urdf"
    urdf_path.write_text(_URDF_WITH_SPHERE_COLLIDER)
    usd_path = _write_usd_with_sphere_collider(tmp_path, "Xform")

    errors = verify(usd_path, str(urdf_path), load_urdf(str(urdf_path)))

    assert any("0 collision geometries < URDF's 1" in e for e in errors), errors
