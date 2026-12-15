"""Fabric generation must preserve physical bodies and reject malformed sphere data."""

from pathlib import Path

import pytest
import torch
import warp as wp
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from fabrics_sim.prod.kinematics import Kinematics
from fabrics_sim.utils.usd_collision_spheres import write_collision_sphere_source
from scripts import build_fabrics_delta


@pytest.fixture
def recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    monkeypatch.setattr(build_fabrics_delta, "CONFIG_DIR", tmp_path)
    for directory in ("USD", "urdf", "collision_spheres"):
        (tmp_path / directory).mkdir()
    write_collision_sphere_source(str(tmp_path / "collision_spheres/probe.usda"), {"base": 0.1})
    (tmp_path / "probe.yaml").write_text(
        yaml.safe_dump(
            {
                "robot": {
                    "body_parts": [
                        {"joint_names": [], "palm_control_point_frames": ["palm_marker"]}
                    ],
                    "default_config_rad": [],
                }
            }
        )
    )
    return {
        "spheres_urdf": "robot.urdf",
        "base": "robot.usda",
        "out_dir": ".",
        "default_prim": "robot",
    }


@pytest.mark.parametrize(
    "frames,radii",
    [
        (["base", "base"], [0.1, 0.2]),
        (["base"], [0.0]),
        (["base"], [-0.1]),
        (["base"], [float("nan")]),
        (["base"], [float("inf")]),
    ],
)
def test_invalid_sphere_data_preserves_existing_delta(
    tmp_path: Path, recipe: dict[str, str], frames: list[str], radii: list[float]
) -> None:
    (tmp_path / "urdf/robot.urdf").write_text('<robot name="robot"><link name="base"/></robot>')
    (tmp_path / "probe.yaml").write_text(
        yaml.safe_dump({"robot": {"body_parts": [], "default_config_rad": []}})
    )
    stage = Usd.Stage.CreateNew(str(tmp_path / "USD/robot.usda"))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/robot").GetPrim())
    for name in ("base", "tip"):
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, f"/robot/{name}").GetPrim())
    stage.GetRootLayer().Save()
    source = Usd.Stage.Open(str(tmp_path / "collision_spheres/probe.usda"))
    targets = []
    for index, frame in enumerate(frames):
        sphere = UsdGeom.Sphere.Define(source, f"/CollisionSpheres/sphere{index}")
        sphere.GetPrim().CreateAttribute("fabrics:collisionFrame", Sdf.ValueTypeNames.Token).Set(frame)
        sphere.CreateRadiusAttr(radii[index])
        targets.append(sphere.GetPath())
    source.GetDefaultPrim().GetRelationship("fabrics:collisionSpheres").SetTargets(targets)
    source.GetRootLayer().Save()
    delta = tmp_path / "USD/probe_fabrics_delta.usda"
    delta.write_text("previous valid artifact")
    with pytest.raises(ValueError, match="sphere|radius"):
        build_fabrics_delta.build_robot("probe", recipe, tmp_path)
    assert delta.read_text() == "previous valid artifact"


@pytest.mark.parametrize("flat", (False, True))
def test_only_declared_fixed_control_frames_are_demoted(
    tmp_path: Path, recipe: dict[str, str], flat: bool
) -> None:
    stage = Usd.Stage.CreateNew(str(tmp_path / "USD/robot.usda"))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/robot").GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    paths = {
        "base": "/robot/base",
        "motor_ctrl": "/robot/base/motor_ctrl",
        "palm_marker": "/robot/base/palm_marker",
        "palm_marker_tip": "/robot/base/palm_marker/palm_marker_tip",
    }
    if flat:
        paths.update(palm_marker="/robot/palm_marker", palm_marker_tip="/robot/palm_marker_tip")
    for path in paths.values():
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(1.0)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.0))
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(paths["base"]))
    for name, distance in (("palm_marker", 0.1), ("palm_marker_tip", 0.3 if flat else 0.2)):
        UsdGeom.Xformable(stage.GetPrimAtPath(paths[name])).AddTranslateOp().Set(
            Gf.Vec3d(distance, 0, 0)
        )
    joints = (
        ("motor", "revolute", "base", "motor_ctrl", 0.0),
        ("marker", "fixed", "base", "palm_marker", 0.1),
        ("tip", "fixed", "palm_marker", "palm_marker_tip", 0.2),
    )
    urdf = ['<robot name="robot">']
    urdf.extend(f'<link name="{name}"/>' for name in paths)
    for name, kind, parent, child, distance in joints:
        schema = UsdPhysics.RevoluteJoint if kind == "revolute" else UsdPhysics.FixedJoint
        joint = schema.Define(stage, f"/robot/{name}_joint")
        joint.CreateBody0Rel().SetTargets([Sdf.Path(paths[parent])])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(paths[child])])
        joint.CreateLocalPos0Attr(Gf.Vec3f(distance, 0, 0))
        urdf.append(
            f'<joint name="{name}" type="{kind}"><parent link="{parent}"/>'
            f'<child link="{child}"/><origin xyz="{distance} 0 0"/></joint>'
        )
    (tmp_path / "urdf/robot.urdf").write_text("".join([*urdf, "</robot>"]))
    stage.GetRootLayer().Save()
    delta = build_fabrics_delta.build_robot("probe", recipe, tmp_path)
    root = Sdf.Layer.CreateAnonymous()
    root.subLayerPaths = [str(delta), str(tmp_path / "USD/robot.usda")]
    result = Usd.Stage.Open(root)
    body = result.GetPrimAtPath(paths["motor_ctrl"])
    assert body.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdPhysics.MassAPI(body).GetMassAttr().Get() == 1.0
    assert result.GetPrimAtPath("/robot/motor_joint").IsActive()
    for name in ("palm_marker", "palm_marker_tip"):
        frames = [prim for prim in result.Traverse() if prim.GetName() == name]
        assert len(frames) == 1
        assert not frames[0].HasAPI(UsdPhysics.RigidBodyAPI)
        assert frames[0].GetAttribute("fabrics:offsetFrame").Get()
    assert not result.GetPrimAtPath("/robot/marker_joint").IsActive()
    assert not result.GetPrimAtPath("/robot/tip_joint").IsActive()

    profile = tmp_path / "profile.usda"
    root.Export(str(profile))
    kin = Kinematics(str(profile), 1, device="cpu")
    assert kin.urdf_info.cspace_names == ["motor_joint"]
    kin.eval(wp.from_torch(torch.tensor([[0.3]])), jacobians=False)
    for name, distance in (("palm_marker", 0.1), ("palm_marker_tip", 0.3)):
        actual = kin.batch_link_transforms_torch[0, kin.link_index_map[name], :3]
        torch.testing.assert_close(actual, torch.tensor([distance, 0, 0]))
