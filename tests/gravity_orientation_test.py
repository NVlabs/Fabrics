"""Gravity feedforward follows each robot's base orientation, with no base actuation."""

import math
from pathlib import Path

import pytest
import torch
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from fabrics_sim.visualization.gravity_compensator import GravityCompensator


@pytest.fixture
def pendulum(tmp_path: Path) -> Path:
    path = tmp_path / "pendulum.usda"
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Robot").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    fixtures = root.GetVariantSets().AddVariantSet("baseFixture")
    fixtures.AddVariant("floating")
    fixtures.SetVariantSelection("floating")
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    for name, mass, com in (("base", 1.0, (0, 0, 0)), ("arm", 2.0, (1, 0, 0))):
        prim = UsdGeom.Xform.Define(stage, f"/Robot/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        api = UsdPhysics.MassAPI.Apply(prim)
        api.CreateMassAttr(mass)
        api.CreateCenterOfMassAttr(Gf.Vec3f(*com))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(1, 1, 1))
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/Robot/shoulder")
    joint.CreateBody0Rel().SetTargets(["/Robot/base"])
    joint.CreateBody1Rel().SetTargets(["/Robot/arm"])
    joint.CreateAxisAttr("Y")
    joint.CreateLowerLimitAttr(-180)
    joint.CreateUpperLimitAttr(180)
    stage.GetRootLayer().Save()
    return path


@pytest.mark.parametrize("warp_kernel", [False, True])
def test_batched_gravity_and_legacy_default(pendulum: Path, warp_kernel: bool) -> None:
    gc = GravityCompensator(
        pendulum,
        1,
        ["shoulder"],
        batch_size=3,
        device="cpu",
        use_warp_kernel=warp_kernel,
    )
    q = torch.tensor([[0.0], [0.0], [math.pi / 2]])
    gravity = torch.tensor([[0.0, 0.0, -9.81], [0.0, 0.0, 9.81], [9.81, 0.0, 0.0]])
    actual = gc.compute(q, gravity_base=gravity).clone()
    torch.testing.assert_close(
        actual[:, 0], torch.tensor([-19.62, 19.62, 19.62]), atol=1e-4, rtol=1e-5
    )
    # A subsequent ordinary fixed-base call must not retain a previous tilt.
    torch.testing.assert_close(gc.compute(torch.zeros_like(q)), torch.full_like(q, -19.62))


def test_rejects_wrong_gravity_batch(pendulum: Path) -> None:
    gc = GravityCompensator(pendulum, 1, ["shoulder"], batch_size=2, device="cpu")
    with pytest.raises(ValueError, match="gravity_base"):
        gc.compute(torch.zeros(2, 1), gravity_base=torch.zeros(1, 3))


@pytest.mark.parametrize("warp_kernel", [False, True])
def test_tilted_gravity_preserves_joint_frame_offset(pendulum: Path, warp_kernel: bool) -> None:
    stage = Usd.Stage.Open(str(pendulum))
    UsdPhysics.Joint(stage.GetPrimAtPath("/Robot/shoulder")).CreateLocalPos1Attr(
        Gf.Vec3f(0.25, 0, 0)
    )
    stage.GetRootLayer().Save()
    gc = GravityCompensator(
        pendulum, 1, ["shoulder"], batch_size=2, device="cpu", use_warp_kernel=warp_kernel
    )
    gravity = torch.tensor([[0.0, 0.0, -9.81], [0.0, 0.0, 9.81]])
    actual = gc.compute(torch.zeros(2, 1), gravity_base=gravity)
    expected = torch.tensor([[-14.715], [14.715]])
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-5)
