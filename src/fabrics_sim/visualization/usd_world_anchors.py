"""Place authored world joints at a referenced robot's scene pose."""

from pxr import Gf, Usd, UsdGeom, UsdPhysics


def place_world_anchors(stage: Usd.Stage, robot_path: str) -> None:
    """Align world-side fixed-joint frames with their placed body-side frames.

    A joint with an empty body relationship expresses that side's frame in
    world coordinates. Translating a robot reference does not translate those
    coordinates. Author placement overrides in the consuming stage before
    physics initialization; the referenced asset remains unchanged.
    """
    transforms = UsdGeom.XformCache()
    for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_path)):
        if not prim.IsA(UsdPhysics.FixedJoint):
            continue
        joint = UsdPhysics.FixedJoint(prim)
        if not joint.GetJointEnabledAttr().Get():
            continue
        bodies = (joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets())
        if bool(bodies[0]) == bool(bodies[1]):
            continue
        body_side = 0 if bodies[0] else 1
        world_side = 1 - body_side
        body = stage.GetPrimAtPath(bodies[body_side][0])
        if not body:
            raise ValueError(f"{prim.GetPath()}: missing joint body {bodies[body_side][0]}")
        local_position = prim.GetAttribute(f"physics:localPos{body_side}").Get()
        local_rotation = prim.GetAttribute(f"physics:localRot{body_side}").Get()
        local_frame = Gf.Matrix4d().SetRotate(Gf.Quatd(local_rotation))
        local_frame.SetTranslateOnly(Gf.Vec3d(local_position))
        world_frame = local_frame * transforms.GetLocalToWorldTransform(body)
        prim.GetAttribute(f"physics:localPos{world_side}").Set(
            Gf.Vec3f(world_frame.ExtractTranslation())
        )
        prim.GetAttribute(f"physics:localRot{world_side}").Set(
            Gf.Quatf(world_frame.ExtractRotationQuat().GetNormalized())
        )
