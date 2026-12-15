"""World pins follow reference placement without modifying the robot asset."""

import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from fabrics_sim.visualization.usd_world_anchors import place_world_anchors


@pytest.mark.parametrize("body_side", [0, 1])
def test_placed_reference_world_pin_preserves_body_frame(tmp_path, body_side):
    asset = Usd.Stage.CreateNew(str(tmp_path / "robot.usda"))
    robot = UsdGeom.Xform.Define(asset, "/Robot")
    asset.SetDefaultPrim(robot.GetPrim())
    body = UsdGeom.Xform.Define(asset, "/Robot/Body")
    body.AddTranslateOp().Set((0.2, 0.0, 0.5))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    joint = UsdPhysics.FixedJoint.Define(asset, "/Robot/Pin")
    joint.GetPrim().GetRelationship(f"physics:body{body_side}").SetTargets([body.GetPath()])
    joint.GetPrim().GetAttribute(f"physics:localPos{body_side}").Set(Gf.Vec3f(0.1, 0.0, 0.0))
    joint.GetPrim().GetAttribute(f"physics:localRot{body_side}").Set(
        Gf.Quatf(Gf.Rotation(Gf.Vec3d(1, 0, 0), 30).GetQuat())
    )
    asset.GetRootLayer().Save()
    original = asset.GetRootLayer().ExportToString()
    scene = Usd.Stage.CreateInMemory()
    for index, position in enumerate(((3, 2, 1), (-3, -2, 1))):
        path = f"/Robot{index}"
        reference = UsdGeom.Xform.Define(scene, path)
        reference.GetPrim().GetReferences().AddReference(asset.GetRootLayer().identifier)
        reference.AddTranslateOp().Set(position)
        reference.AddRotateZOp().Set(90)
        place_world_anchors(scene, path)
        pin = scene.GetPrimAtPath(f"{path}/Pin")
        world_side = 1 - body_side
        anchor_position = pin.GetAttribute(f"physics:localPos{world_side}").Get()
        anchor_rotation = pin.GetAttribute(f"physics:localRot{world_side}").Get()
        placed_frame = Gf.Matrix4d().SetRotate(Gf.Quatd(anchor_rotation))
        placed_frame.SetTranslateOnly(Gf.Vec3d(anchor_position))
        body_frame = Gf.Matrix4d().SetRotate(
            Gf.Quatd(pin.GetAttribute(f"physics:localRot{body_side}").Get())
        )
        body_frame.SetTranslateOnly(Gf.Vec3d(0.1, 0, 0))
        expected = body_frame * UsdGeom.XformCache().GetLocalToWorldTransform(
            scene.GetPrimAtPath(f"{path}/Body")
        )
        assert Gf.IsClose(placed_frame, expected, 1e-6)
    assert asset.GetRootLayer().ExportToString() == original
