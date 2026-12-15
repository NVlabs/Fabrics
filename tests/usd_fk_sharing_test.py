"""Shared FK preserves USD selections and differentiable workspace ownership."""

from pathlib import Path

import pytest
import torch
import warp as wp
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from fabrics_sim.taskmaps.robot_frame_origins_taskmap import (
    RobotFrameOriginsTaskMap,
    begin_fk_pool_step,
    end_fk_pool_step,
)


@pytest.fixture(params=("cpu", "cuda:0"))
def device(request: pytest.FixtureRequest) -> str:
    if request.param == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    wp.init()
    return request.param


@pytest.fixture
def variant_usd(tmp_path: Path) -> str:
    path = tmp_path / "arm.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/robot").GetPrim()
    stage.SetDefaultPrim(root)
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
    joint.CreateAxisAttr("Z")
    joint.CreateLowerLimitAttr(-90.0)
    joint.CreateUpperLimitAttr(90.0)
    variants = root.GetVariantSets().AddVariantSet("armLength")
    for name, length in (("short", 1.0), ("long", 2.0)):
        variants.AddVariant(name)
        variants.SetVariantSelection(name)
        with variants.GetVariantEditContext():
            joint.CreateLocalPos1Attr(Gf.Vec3f(-length, 0, 0))
    variants.SetVariantSelection("short")
    stage.GetRootLayer().Save()
    return str(path)


def expected_position(q: torch.Tensor, length: float) -> torch.Tensor:
    return length * torch.cat((q.cos(), q.sin(), torch.zeros_like(q)), dim=1)


def test_fk_pool_separates_usd_variants(variant_usd: str, device: str) -> None:
    short = RobotFrameOriginsTaskMap(
        variant_usd, ["tip"], 2, device, usd_variants={"armLength": "short"}
    )
    long = RobotFrameOriginsTaskMap(
        variant_usd, ["tip"], 2, device, usd_variants={"armLength": "long"}
    )
    twin = RobotFrameOriginsTaskMap(
        variant_usd, ["tip"], 2, device, usd_variants={"armLength": "long"}
    )
    assert twin.share_kinematics_with(long)
    assert not long.share_kinematics_with(short)
    # More live inputs than pool slots exercises both allocation and eviction.
    inputs = [torch.tensor([[angle], [-angle]], device=device) for angle in (0.1, 0.2, 0.3, 0.4)]
    with torch.no_grad():
        begin_fk_pool_step()
        try:
            for q in inputs:
                for taskmap, length in ((short, 1.0), (long, 2.0), (twin, 2.0)):
                    position, _ = taskmap(q, None)
                    torch.testing.assert_close(position, expected_position(q, length))
        finally:
            end_fk_pool_step()


@pytest.mark.parametrize("variant,length", (("short", 1.0), ("long", 2.0)))
def test_retained_usd_fk_gradients(
    variant_usd: str, device: str, variant: str, length: float
) -> None:
    taskmap = RobotFrameOriginsTaskMap(
        variant_usd, ["tip"], 2, device, usd_variants={"armLength": variant}
    )
    inputs = [
        torch.tensor([[angle], [-angle]], device=device, requires_grad=True) for angle in (0.2, 0.6)
    ]
    losses = []
    for q in inputs:
        position, _ = taskmap(q, None)
        torch.testing.assert_close(position, expected_position(q, length))
        losses.append(position.sum())
    for q, loss in zip(inputs, losses, strict=True):
        expected = length * (q.cos() - q.sin())
        for _ in range(2):
            actual = torch.autograd.grad(loss, q, retain_graph=True)[0]
            torch.testing.assert_close(actual, expected)
