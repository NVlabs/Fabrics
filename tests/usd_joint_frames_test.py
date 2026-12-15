"""USD child joint frames need not coincide with body origins."""

from pathlib import Path

import pytest
import torch
import warp as wp
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from fabrics_sim.prod.kinematics import Kinematics


@pytest.mark.parametrize("thread_across_links", [False, True])
def test_offset_child_origin_jacobian_and_velocity(
    tmp_path: Path, thread_across_links: bool
) -> None:
    path = tmp_path / "offset.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/robot").GetPrim())
    for name in ("base", "tip"):
        body = UsdGeom.Xform.Define(stage, f"/robot/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        mass = UsdPhysics.MassAPI.Apply(body)
        mass.CreateMassAttr(1.0)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.0))
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/robot/base"))
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/robot/hinge")
    joint.CreateBody0Rel().SetTargets(["/robot/base"])
    joint.CreateBody1Rel().SetTargets(["/robot/tip"])
    joint.CreateLocalPos1Attr(Gf.Vec3f(-1, 0, 0))
    joint.CreateAxisAttr("Z")
    joint.CreateLowerLimitAttr(-90.0)
    joint.CreateUpperLimitAttr(90.0)
    stage.GetRootLayer().Save()
    kin = Kinematics(str(path), 1, device="cpu", thread_across_links=thread_across_links)
    q = torch.tensor([[0.3]])
    qd = torch.tensor([[0.7]])
    kin.eval(wp.from_torch(q), wp.from_torch(qd), jacobians=True)
    tip = kin.link_index_map["tip"]
    expected_jacobian = torch.tensor([-torch.sin(q[0, 0]), torch.cos(q[0, 0]), 0.0])
    torch.testing.assert_close(kin.batch_link_jacobians_torch[0, tip, 0], expected_jacobian)
    torch.testing.assert_close(
        kin.batch_link_spatial_velocities_torch[0, tip, 3:], 0.7 * expected_jacobian
    )


@pytest.mark.parametrize("use_warp_kernel", [False, True])
@pytest.mark.parametrize("offset", [0.0, -1.0])
def test_gravity_compensation_matches_potential_gradient(
    tmp_path: Path, use_warp_kernel: bool, offset: float
) -> None:
    from fabrics_sim.visualization.gravity_compensator import GravityCompensator

    path = tmp_path / "pendulum.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/robot").GetPrim())
    for name in ("base", "tip"):
        body = UsdGeom.Xform.Define(stage, f"/robot/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        mass = UsdPhysics.MassAPI.Apply(body)
        mass.CreateMassAttr(1.0)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.0))
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/robot/base"))
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/robot/hinge")
    joint.CreateBody0Rel().SetTargets(["/robot/base"])
    joint.CreateBody1Rel().SetTargets(["/robot/tip"])
    joint.CreateLocalPos1Attr(Gf.Vec3f(offset, 0, 0))
    joint.CreateAxisAttr("Y")
    joint.CreateLowerLimitAttr(-90.0)
    joint.CreateUpperLimitAttr(90.0)
    stage.GetRootLayer().Save()
    comp = GravityCompensator(
        str(path), 1, ["hinge"], device="cpu", use_warp_kernel=use_warp_kernel
    )
    angle = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    potential = 9.81 * offset * torch.sin(angle)
    expected = torch.autograd.grad(potential, angle)[0].item()
    actual = comp.compute(torch.tensor([[0.3]])).item()
    assert actual == pytest.approx(expected, abs=2e-6)
