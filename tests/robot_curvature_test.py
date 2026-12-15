"""Robot curvature against independent double-precision planar-arm derivatives."""

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import warp as wp

from fabrics_sim.prod.kinematics import Kinematics
from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotFrameOriginsTaskMap
from fabrics_sim.utils.warp_compat import WP_JOINT_PRISMATIC, WP_JOINT_REVOLUTE

URDF = str(Path(__file__).parent / "fixtures" / "planar_arm.urdf")


def reference_position(
    kin: Kinematics, targets: list[int], reference: int | None
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Independent float64 matrix FK for differentiating twice with Torch JVP."""

    def matrix(values: torch.Tensor) -> torch.Tensor:
        xyz, quat = values[:3], values[3:]
        quat = quat / quat.norm()
        vector, scalar = quat[:3], quat[3]
        skew = torch.linalg.cross(vector.expand(3, -1), torch.eye(3, dtype=torch.float64), dim=-1).T
        rotation = torch.eye(3, dtype=torch.float64) + 2 * scalar * skew + 2 * skew @ skew
        result = torch.eye(4, dtype=torch.float64)
        result[:3, :3], result[:3, 3] = rotation, xyz
        return result

    parents = kin.joint_parents.numpy().tolist()
    kinds = kin.joint_types.numpy().tolist()
    coordinates = kin.link2cspace.numpy().tolist()
    parent_frames = [
        matrix(t) for t in torch.from_numpy(kin.joint_transforms_in_parent_coords.numpy()).double()
    ]
    child_inverse = [
        torch.linalg.inv(matrix(t))
        for t in torch.from_numpy(kin.joint_transforms_in_child_coords.numpy()).double()
    ]
    axes = torch.from_numpy(kin.local_joint_axes.numpy()).double()

    def position(q: torch.Tensor) -> torch.Tensor:
        poses = []
        identity = torch.eye(4, dtype=q.dtype, device=q.device).expand(q.shape[0], -1, -1)
        for index, parent in enumerate(parents):
            motion = identity.clone()
            axis = axes[index].to(q.device)
            if kinds[index] == WP_JOINT_REVOLUTE:
                axis = axis / axis.norm()
                angle = q[:, coordinates[index], None, None]
                skew = torch.linalg.cross(
                    axis.expand(3, -1), torch.eye(3, dtype=q.dtype, device=q.device), dim=-1
                ).T
                motion[:, :3, :3] = (
                    identity[:, :3, :3] + angle.sin() * skew + (1 - angle.cos()) * (skew @ skew)
                )
            elif kinds[index] == WP_JOINT_PRISMATIC:
                motion[:, :3, 3] = q[:, coordinates[index], None] * axis
            parent_pose = identity if parent < 0 else poses[parent]
            poses.append(
                parent_pose
                @ parent_frames[index].to(q.device)
                @ motion
                @ child_inverse[index].to(q.device)
            )
        points = torch.stack([poses[index][:, :3, 3] for index in targets], 1)
        if reference is not None:
            ref = poses[reference]
            points = torch.einsum(
                "bij,bnj->bni", ref[:, :3, :3].transpose(1, 2), points - ref[:, None, :3, 3]
            )
        return points.flatten(1)

    return position


def reference_curvature(
    position: Callable[[torch.Tensor], torch.Tensor], q: torch.Tensor, qd: torch.Tensor
) -> torch.Tensor:
    def velocity(state: torch.Tensor) -> torch.Tensor:
        return torch.func.jvp(position, (state,), (qd,))[1]

    return torch.func.jvp(velocity, (q,), (qd,))[1]


def planar_curvature(q: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
    shoulder, elbow = q.unbind(-1)
    vs, ve = qd.unbind(-1)
    angle = shoulder + elbow
    return -torch.stack(
        (
            shoulder.cos() * vs.square() + angle.cos() * (vs + ve).square(),
            shoulder.sin() * vs.square() + angle.sin() * (vs + ve).square(),
            torch.zeros_like(shoulder),
        ),
        dim=-1,
    )


def test_curvature_matches_float64_reference() -> None:
    taskmap = RobotFrameOriginsTaskMap(URDF, ["tip"], 64, "cpu")
    generator = torch.Generator().manual_seed(521)
    q = torch.randn(64, 2, generator=generator)
    qd = torch.randn(64, 2, generator=generator)
    _, _, actual = taskmap.forward_kinematics(q, qd, None)
    expected = planar_curvature(q.double(), qd.double()).float()
    torch.testing.assert_close(actual, expected, atol=5e-6, rtol=5e-6)


@pytest.mark.parametrize("reference", [None, "upper"])
def test_curvature_gradients(reference: str | None) -> None:
    taskmap = RobotFrameOriginsTaskMap(URDF, ["tip"], 2, "cpu", reference_frame_name=reference)
    q = torch.tensor([[0.7, -0.4], [-0.8, 0.5]], requires_grad=True)
    qd = torch.tensor([[0.3, 1.2], [-0.6, 0.4]], requires_grad=True)
    _, _, actual = taskmap.forward_kinematics(q, qd, None)
    if reference is None:
        expected = planar_curvature(q.double(), qd.double())
    else:
        elbow = q.double()[:, 1]
        speed = qd.double()[:, 1]
        expected = (
            -torch.stack((elbow.cos(), elbow.sin(), torch.zeros_like(elbow)), -1)
            * speed[:, None].square()
        )
    torch.testing.assert_close(actual, expected.float(), atol=5e-6, rtol=5e-6)
    expected_grad = torch.autograd.grad(expected.square().sum(), (q, qd))
    for _ in range(2):
        actual_grad = torch.autograd.grad(actual.square().sum(), (q, qd), retain_graph=True)
        for got, want in zip(actual_grad, expected_grad, strict=True):
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("reference", [None, "upper", "forearm"])
@pytest.mark.parametrize("prismatic", [False, True])
def test_spatial_chain_with_child_offsets(
    tmp_path: Path, reference: str | None, prismatic: bool
) -> None:
    source = Path(URDF).read_text().replace('xyz="1 0 0"', 'xyz="0.7 0.2 -0.3" rpy="0.3 -0.4 0.5"')
    if prismatic:
        source = source.replace('name="elbow" type="revolute"', 'name="elbow" type="prismatic"')
    path = tmp_path / "spatial.urdf"
    path.write_text(source)
    taskmap = RobotFrameOriginsTaskMap(
        str(path), ["tip", "forearm"], 2, "cpu", reference_frame_name=reference
    )
    kin = taskmap.robot_kinematics
    frames = kin.joint_transforms_in_child_coords.numpy()
    frames[kin.get_link_index("forearm")] = list(
        wp.transform(wp.vec3(0.1, -0.2, 0.3), wp.quat_rpy(0.2, 0.3, -0.1))
    )
    kin.joint_transforms_in_child_coords.assign(frames)
    q = torch.tensor([[0.7, -0.4], [-0.8, 0.5]], requires_grad=True)
    qd = torch.tensor([[0.3, 1.2], [-0.6, 0.4]], requires_grad=True)
    position = reference_position(
        kin,
        taskmap.link_indices.tolist(),
        None if reference is None else kin.get_link_index(reference),
    )
    expected = reference_curvature(position, q.double(), qd.double())
    _, _, actual = taskmap.forward_kinematics(q, qd, None)
    torch.testing.assert_close(actual, expected.float(), rtol=1e-5, atol=3e-6)
    expected_grad = torch.autograd.grad(expected.square().sum(), (q, qd))
    actual_grad = torch.autograd.grad(actual.square().sum(), (q, qd))
    for got, want in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(got, want, rtol=2e-5, atol=1e-5)


@pytest.mark.parametrize("mimic", [False, True])
def test_curvature_reorders_and_expands_velocities(mimic: bool) -> None:
    options = {"fabric_cspace_names": ["elbow", "shoulder"]}
    if mimic:
        options = {
            "fabric_cspace_names": ["shoulder"],
            "mimic_info": {
                "has_mimics": True,
                "mimics_raw": {"elbow": {"master": "shoulder", "multiplier": -0.7, "offset": 0.2}},
            },
        }
    taskmap = RobotFrameOriginsTaskMap(URDF, ["tip"], 2, "cpu", **options)
    q = torch.tensor([[0.3, 0.7], [-0.2, 0.4]])[:, : 1 if mimic else 2].clone().requires_grad_()
    qd = torch.tensor([[0.4, 0.5], [0.3, -0.8]])[:, : 1 if mimic else 2].clone().requires_grad_()
    if mimic:
        q_ref = torch.cat((q, -0.7 * q + 0.2), -1)
        qd_ref = torch.cat((qd, -0.7 * qd), -1)
    else:
        q_ref, qd_ref = q.flip(-1), qd.flip(-1)
    expected = planar_curvature(q_ref.double(), qd_ref.double())
    _, _, actual = taskmap.forward_kinematics(q, qd, None)
    torch.testing.assert_close(actual, expected.float(), rtol=1e-5, atol=3e-6)
    expected_grad = torch.autograd.grad(expected.square().sum(), (q, qd))
    actual_grad = torch.autograd.grad(actual.square().sum(), (q, qd))
    for got, want in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(got, want, rtol=2e-5, atol=1e-5)


@pytest.mark.parametrize("q_grad,qd_grad", [(True, False), (False, True), (True, True)])
def test_retained_curvature_does_not_alias_later_evaluations(q_grad: bool, qd_grad: bool) -> None:
    taskmap = RobotFrameOriginsTaskMap(URDF, ["tip"], 1, "cpu")
    q = torch.tensor([[0.7, -0.4]], requires_grad=q_grad)
    qd = torch.tensor([[0.3, 1.2]], requires_grad=qd_grad)
    _, _, first = taskmap.forward_kinematics(q, qd, None)
    expected = planar_curvature(q.double(), qd.double())
    taskmap.forward_kinematics(q * 2, qd * 3, None)
    inputs = tuple(t for t in (q, qd) if t.requires_grad)
    expected_grad = torch.autograd.grad(expected.square().sum(), inputs)
    for _ in range(2):
        actual_grad = torch.autograd.grad(first.square().sum(), inputs, retain_graph=True)
        for got, want in zip(actual_grad, expected_grad, strict=True):
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_long_chain_preserves_curvature_gradients(tmp_path: Path) -> None:
    # Exceed Warp's default unroll limit so a dynamic recurrence cannot silently
    # reintroduce overwritten intermediate states in the backward pass.
    links = []
    parent = "tip"
    for index in range(18):
        child = f"extension_{index}"
        links.append(
            f'<link name="{child}"/><joint name="fixed_{index}" type="fixed">'
            f'<parent link="{parent}"/><child link="{child}"/>'
            '<origin xyz="0.02 -0.01 0.03" rpy="0.1 -0.2 0.3"/></joint>'
        )
        parent = child
    path = tmp_path / "long.urdf"
    path.write_text(Path(URDF).read_text().replace("</robot>", "".join(links) + "</robot>"))
    taskmap = RobotFrameOriginsTaskMap(str(path), [parent], 1, "cpu")
    q = torch.tensor([[0.7, -0.4]], requires_grad=True)
    qd = torch.tensor([[0.3, 1.2]], requires_grad=True)
    position = reference_position(taskmap.robot_kinematics, taskmap.link_indices.tolist(), None)
    expected = reference_curvature(position, q.double(), qd.double())
    _, _, actual = taskmap.forward_kinematics(q, qd, None)
    torch.testing.assert_close(actual, expected.float(), atol=2e-5, rtol=2e-5)
    expected_grad = torch.autograd.grad(expected.square().sum(), (q, qd))
    actual_grad = torch.autograd.grad(actual.square().sum(), (q, qd))
    for got, want in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(got, want, atol=3e-5, rtol=3e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("gradients", [False, True])
def test_cuda_graph_replay_updates_curvature_and_gradients(gradients: bool) -> None:
    taskmap = RobotFrameOriginsTaskMap(URDF, ["tip"], 2, "cuda:0")
    q = torch.tensor([[0.7, -0.4], [-0.8, 0.5]], device="cuda:0", requires_grad=gradients)
    qd = torch.tensor([[0.3, 1.2], [-0.6, 0.4]], device="cuda:0", requires_grad=gradients)

    def evaluate() -> tuple[torch.Tensor, ...]:
        _, _, result = taskmap.forward_kinematics(q, qd, None)
        if gradients:
            return (result, *torch.autograd.grad(result.square().sum(), (q, qd)))
        return (result,)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        for _ in range(3):
            evaluate()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = evaluate()
    torch.cuda.current_stream().wait_stream(stream)
    for shift in (0.0, 0.2, -0.1):
        with torch.no_grad():
            q.add_(shift)
            qd.add_(shift / 2)
        graph.replay()
        q_ref = q.detach().clone().requires_grad_(gradients)
        qd_ref = qd.detach().clone().requires_grad_(gradients)
        expected = planar_curvature(q_ref.double(), qd_ref.double())
        torch.testing.assert_close(outputs[0], expected.float(), atol=1e-5, rtol=1e-5)
        if gradients:
            expected_grad = torch.autograd.grad(expected.square().sum(), (q_ref, qd_ref))
            for got, want in zip(outputs[1:], expected_grad, strict=True):
                torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)
