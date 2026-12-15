"""Mixed USD joints match independent float64 transforms and central differences."""

from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp
from numpy.typing import NDArray
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from fabrics_sim.prod.kinematics import Kinematics

FloatArray = NDArray[np.float64]
# kind, axis, parent-frame position/XYZ angles, child-frame position/XYZ angles
JOINTS = (
    ("revolute", "Y", (0.1, -0.2, 0.3), (0.2, -0.1, 0.3), (-0.2, 0.1, 0.0), (0.1, 0.3, -0.2)),
    ("prismatic", "X", (0.3, 0.1, -0.2), (-0.3, 0.2, 0.1), (0.1, -0.1, 0.2), (0.2, -0.4, 0.1)),
    ("fixed", "Z", (0.0, 0.2, 0.1), (0.4, -0.2, 0.1), (0.0, -0.1, 0.0), (-0.1, 0.2, 0.3)),
    ("revolute", "Z", (0.2, 0.0, 0.1), (0.3, 0.1, -0.2), (-0.1, 0.2, 0.0), (0.2, 0.1, 0.4)),
)


def transform(position: tuple[float, ...], angles: tuple[float, ...]) -> FloatArray:
    result = np.eye(4)
    for axis, angle in enumerate(angles):
        vector = np.eye(3)[axis]
        cross = np.cross(vector, np.eye(3)).T
        rotation = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)
        result[:3, :3] = rotation @ result[:3, :3]
    result[:3, 3] = position
    return result


def forward(q: FloatArray) -> FloatArray:
    frames = [np.eye(4)]
    active = 0
    for kind, axis, parent_position, parent_angles, child_position, child_angles in JOINTS:
        motion = np.eye(4)
        axis_index = "XYZ".index(axis)
        if kind == "revolute":
            angles = np.zeros(3)
            angles[axis_index] = q[active]
            motion = transform((0, 0, 0), tuple(angles))
            active += 1
        elif kind == "prismatic":
            motion[axis_index, 3] = q[active]
            active += 1
        elif kind != "fixed":
            raise ValueError(kind)
        frames.append(
            frames[-1]
            @ transform(parent_position, parent_angles)
            @ motion
            @ np.linalg.inv(transform(child_position, child_angles))
        )
    return np.stack(frames)


def usd_orientation(angles: tuple[float, ...]) -> Gf.Quatf:
    rotation = Gf.Rotation(Gf.Vec3d(1, 0, 0), 0.0)
    for axis, angle in enumerate(angles):
        rotation *= Gf.Rotation(Gf.Vec3d(*np.eye(3)[axis]), float(np.rad2deg(angle)))
    return Gf.Quatf(rotation.GetQuat())


@pytest.fixture
def mixed_chain(tmp_path: Path) -> Path:
    path = tmp_path / "mixed.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/robot").GetPrim())
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    for index in range(len(JOINTS) + 1):
        body = UsdGeom.Xform.Define(stage, f"/robot/link{index}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        mass = UsdPhysics.MassAPI.Apply(body)
        mass.CreateMassAttr(1.0)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.0))
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/robot/link0"))
    schemas = {
        "fixed": UsdPhysics.FixedJoint,
        "revolute": UsdPhysics.RevoluteJoint,
        "prismatic": UsdPhysics.PrismaticJoint,
    }
    for index, (kind, axis, parent_pos, parent_angles, child_pos, child_angles) in enumerate(
        JOINTS
    ):
        joint = schemas[kind].Define(stage, f"/robot/joint{index}")
        joint.CreateBody0Rel().SetTargets([f"/robot/link{index}"])
        joint.CreateBody1Rel().SetTargets([f"/robot/link{index + 1}"])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*parent_pos))
        joint.CreateLocalPos1Attr(Gf.Vec3f(*child_pos))
        joint.CreateLocalRot0Attr(usd_orientation(parent_angles))
        joint.CreateLocalRot1Attr(usd_orientation(child_angles))
        if kind != "fixed":
            joint.CreateAxisAttr(axis)
    stage.GetRootLayer().Save()
    return path


@pytest.mark.parametrize("device", ("cpu", "cuda:0"))
@pytest.mark.parametrize("thread_across_links", (False, True))
def test_mixed_joint_fk_jacobians_and_velocities_match_oracle(
    mixed_chain: Path, device: str, thread_across_links: bool
) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    kin = Kinematics(str(mixed_chain), 32, device=device, thread_across_links=thread_across_links)
    rng = np.random.default_rng(413)
    q = torch.tensor(rng.uniform(-0.5, 0.5, (32, 3)), dtype=torch.float32, device=device)
    qd = torch.tensor(rng.uniform(-0.3, 0.3, (32, 3)), dtype=torch.float32, device=device)
    assert kin.urdf_info.cspace_names == ["joint0", "joint1", "joint3"]
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    kin.eval(wp.from_torch(q), wp.from_torch(qd), jacobians=True)
    if device.startswith("cuda"):
        wp.synchronize_device(device)
    frames = [kin.link_index_map[f"link{index}"] for index in range(5)]
    positions = kin.batch_link_transforms_torch[:, frames, :3].detach().cpu().numpy()
    jacobians = kin.batch_link_jacobians_torch[:, frames].detach().cpu().numpy()
    velocities = kin.batch_link_spatial_velocities_torch[:, frames, 3:].detach().cpu().numpy()
    for batch, (angles, rates) in enumerate(zip(q.cpu().numpy(), qd.cpu().numpy(), strict=True)):
        state = angles.astype(np.float64)
        expected = forward(state)[:, :3, 3]
        delta = np.eye(3) * 1e-5
        jacobian = np.stack(
            [
                (forward(state + step)[:, :3, 3] - forward(state - step)[:, :3, 3]) / 2e-5
                for step in delta
            ],
            axis=1,
        )
        np.testing.assert_allclose(positions[batch], expected, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(jacobians[batch], jacobian, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(
            velocities[batch], np.einsum("ljc,j->lc", jacobian, rates), rtol=2e-5, atol=2e-6
        )
