"""FK storage ownership and mimic expansion against independent planar-arm formulas."""

import gc
import weakref
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import warp as wp

from fabrics_sim.prod import kinematics
from fabrics_sim.taskmaps.robot_frame_origins_taskmap import (
    RobotFrameOriginsTaskMap,
    RobotKinematics,
    begin_fk_pool_step,
    end_fk_pool_step,
)
from tests.fabric_optimization_regressions_test import make_differentiable_fabric

URDF = str(Path(__file__).parent / "fixtures" / "planar_arm.urdf")


@pytest.fixture(params=("cpu", "cuda:0"))
def device(request: pytest.FixtureRequest) -> str:
    if request.param == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def planar_position(q: torch.Tensor) -> torch.Tensor:
    shoulder, elbow = q.unbind(dim=1)
    return torch.stack(
        (
            shoulder.cos() + (shoulder + elbow).cos(),
            shoulder.sin() + (shoulder + elbow).sin(),
            torch.zeros_like(shoulder),
        ),
        dim=1,
    )


def planar_jacobian(q: torch.Tensor) -> torch.Tensor:
    shoulder, elbow = q.unbind(dim=1)
    angle = shoulder + elbow
    return torch.stack(
        (
            torch.stack((-shoulder.sin() - angle.sin(), -angle.sin()), dim=1),
            torch.stack((shoulder.cos() + angle.cos(), angle.cos()), dim=1),
            torch.zeros_like(q),
        ),
        dim=1,
    )


def test_new_workspace_has_independent_zeroed_buffers_and_adjoints(device: str) -> None:
    wp.init()
    original = kinematics.Kinematics(URDF, 2, False, device=device)
    original_buffers = (
        original.batch_link_transforms,
        original.batch_link_spatial_velocities,
        original.batch_joint_axes,
        original.batch_link_jacobians,
    )
    with torch.no_grad():
        for buffer in original_buffers:
            wp.to_torch(buffer).fill_(7.0)
            wp.to_torch(buffer.grad).fill_(3.0)
    workspace = original.create_workspace()
    assert workspace.model is original.model
    assert workspace.urdf_info is original.urdf_info
    buffers = (
        workspace.batch_link_transforms,
        workspace.batch_link_spatial_velocities,
        workspace.batch_joint_axes,
        workspace.batch_link_jacobians,
    )
    for fresh, previous in zip(buffers, original_buffers, strict=True):
        assert fresh.ptr != previous.ptr
        assert fresh.grad.ptr != previous.grad.ptr
        assert torch.count_nonzero(wp.to_torch(fresh)) == 0
        assert torch.count_nonzero(wp.to_torch(fresh.grad)) == 0
        assert torch.all(wp.to_torch(previous) == 7.0)
        assert torch.all(wp.to_torch(previous.grad) == 3.0)


def test_differentiable_fk_uses_cached_model_with_independent_live_workspaces(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    wp.init()
    taskmap = RobotFrameOriginsTaskMap(URDF, ["tip"], 1, device)
    parse = Mock(side_effect=AssertionError("differentiable FK must not reparse the URDF"))
    build = Mock(side_effect=AssertionError("differentiable FK must not rebuild a model"))
    monkeypatch.setattr(kinematics, "parse_urdf", parse)
    monkeypatch.setattr(kinematics, "ModelBuilder", build)
    workspaces: list[weakref.ReferenceType[kinematics.Kinematics]] = []
    original = kinematics.Kinematics.eval

    def record_workspace(
        kin: kinematics.Kinematics,
        batch_q: wp.array,
        batch_qd: wp.array | None = None,
        jacobians: bool = False,
        thread_across_links: bool | None = None,
    ) -> None:
        workspaces.append(weakref.ref(kin))
        original(kin, batch_q, batch_qd, jacobians, thread_across_links)

    monkeypatch.setattr(kinematics.Kinematics, "eval", record_workspace)
    q = torch.tensor([[0.2, 0.3]], device=device, requires_grad=True)
    weights = torch.tensor([[1.0, 0.4, 0.0]], device=device)
    x, jac = taskmap(q, None)
    expected_x, expected_jac = planar_position(q), planar_jacobian(q)
    torch.testing.assert_close(x, expected_x)
    torch.testing.assert_close(jac, expected_jac)
    loss = (x * weights).sum() + jac.sum()
    expected = torch.autograd.grad((expected_x * weights).sum() + expected_jac.sum(), q)[0]
    first = torch.autograd.grad(loss, q, retain_graph=True)[0]
    torch.testing.assert_close(first, expected, rtol=1e-5, atol=1e-6)
    assert workspaces[0]() is not None

    other_q = torch.tensor([[0.9, -0.7]], device=device, requires_grad=True)
    other_x, other_jac = taskmap(other_q, None)
    other_expected = torch.autograd.grad(
        (planar_position(other_q) * weights).sum() + planar_jacobian(other_q).sum(), other_q
    )[0]
    other_grad = torch.autograd.grad((other_x * weights).sum() + other_jac.sum(), other_q)[0]
    torch.testing.assert_close(other_grad, other_expected, rtol=1e-5, atol=1e-6)
    assert workspaces[0]() is not workspaces[1]()

    # A backward does not end the first workspace's lifetime when its graph is retained.
    second = torch.autograd.grad(loss, q)[0]
    torch.testing.assert_close(first, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(second, expected, rtol=1e-5, atol=1e-6)
    parse.assert_not_called()
    build.assert_not_called()
    del x, jac, loss, other_x, other_jac
    gc.collect()
    # Completed eager workspaces are cached until the owning taskmap is released.
    del taskmap
    gc.collect()
    assert all(workspace() is None for workspace in workspaces)


@pytest.mark.parametrize("disable_pool", ("0", "1"))
@pytest.mark.parametrize("same_map", (False, True))
@pytest.mark.parametrize("same_input", (False, True))
@pytest.mark.parametrize("in_step", (False, True))
def test_retained_fk_gradients_match_planar_arm(
    monkeypatch: pytest.MonkeyPatch,
    disable_pool: str,
    same_map: bool,
    same_input: bool,
    in_step: bool,
    device: str,
) -> None:
    wp.init()
    monkeypatch.setenv("FABRICS_SIM_DISABLE_FK_POOL", disable_pool)
    first = RobotFrameOriginsTaskMap(URDF, ["tip"], 1, device)
    second = first if same_map else RobotFrameOriginsTaskMap(URDF, ["tip"], 1, device)
    fabric = make_differentiable_fabric(device=device)
    fabric.add_taskmap("first", first, graph_capturable=False)
    fabric.add_taskmap("second", second, graph_capturable=False)
    positions = [
        torch.tensor([[0.2, 0.3]], device=device, requires_grad=True),
        torch.tensor([[0.9, -0.7]], device=device, requires_grad=True),
    ]
    if same_input:
        positions[1] = positions[0]
    weights = torch.tensor([[1.0, 0.4, 0.0]], device=device)
    if in_step:
        begin_fk_pool_step()
    try:
        actual_positions = [
            taskmap(q, None)[0] for taskmap, q in zip((first, second), positions, strict=True)
        ]
    finally:
        if in_step:
            end_fk_pool_step()
    expected_positions = [planar_position(q) for q in positions]
    for actual, expected in zip(actual_positions, expected_positions, strict=True):
        torch.testing.assert_close(actual, expected)
    actual = torch.autograd.grad(sum((x * weights).sum() for x in actual_positions), positions)
    expected = torch.autograd.grad(sum((x * weights).sum() for x in expected_positions), positions)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("multiplier,offset", ((2.0, 0.0), (1.0, 0.4)))
def test_shared_fk_distinguishes_caller_supplied_mimic_expansions(
    multiplier: float,
    offset: float,
    device: str,
) -> None:
    wp.init()
    maps = []
    fabric = make_differentiable_fabric(device=device)
    for index, (scale, shift) in enumerate(((1.0, 0.0), (multiplier, offset))):
        taskmap = RobotFrameOriginsTaskMap(
            URDF,
            ["tip"],
            1,
            device,
            fabric_cspace_names=["shoulder"],
            mimic_info={
                "has_mimics": True,
                "mimics_raw": {
                    "elbow": {"master": "shoulder", "multiplier": scale, "offset": shift},
                },
            },
        )
        fabric.add_taskmap(str(index), taskmap, graph_capturable=False)
        maps.append(taskmap)
    q = torch.tensor([[0.3]], device=device)
    begin_fk_pool_step()
    try:
        results = [taskmap(q, None) for taskmap in maps]
    finally:
        end_fk_pool_step()
    for (position, jacobian), (scale, shift) in zip(
        results, ((1.0, 0.0), (multiplier, offset)), strict=True
    ):
        expected = planar_position(torch.cat((q, q * scale + shift), dim=1))
        angle = q * (1 + scale) + shift
        expected_jacobian = torch.stack(
            (
                -q.sin() - (1 + scale) * angle.sin(),
                q.cos() + (1 + scale) * angle.cos(),
                torch.zeros_like(q),
            ),
            dim=1,
        )
        torch.testing.assert_close(position, expected)
        torch.testing.assert_close(jacobian, expected_jacobian)


def test_reference_transform_survives_sibling_fk_evaluation(device: str) -> None:
    wp.init()
    first = RobotFrameOriginsTaskMap(URDF, ["tip"], 1, device, reference_frame_name="tip")
    second = RobotFrameOriginsTaskMap(URDF, ["tip"], 1, device)
    fabric = make_differentiable_fabric(device=device)
    fabric.add_taskmap("first", first, graph_capturable=False)
    fabric.add_taskmap("second", second, graph_capturable=False)
    q = torch.tensor([[0.2, 0.3]], device=device)
    rotation, translation = first.get_reference_frame_world_transform(q)
    expected_rotation = rotation.clone()
    second(torch.tensor([[0.9, -0.7]], device=device), None)
    torch.testing.assert_close(translation, planar_position(q))
    torch.testing.assert_close(rotation, expected_rotation)


def test_retained_fk_backward_accumulates_without_mutating_previous_gradients(device: str) -> None:
    wp.init()
    taskmap = RobotFrameOriginsTaskMap(URDF, ["tip"], 1, device)
    q = torch.tensor([[0.2, 0.3]], device=device, requires_grad=True)
    expected_q = q.detach().clone().requires_grad_()
    expected = torch.autograd.grad(planar_position(expected_q).sum(), expected_q)[0]
    loss = taskmap(q, None)[0].sum()
    assert q.grad is None
    first = torch.autograd.grad(loss, q, retain_graph=True)[0]
    loss.backward(retain_graph=True)
    loss.backward()
    torch.testing.assert_close(first, expected)
    torch.testing.assert_close(q.grad, 2 * expected)


def test_completed_eager_fk_reuses_workspace_without_changing_saved_results(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    wp.init()
    taskmap = RobotFrameOriginsTaskMap(URDF, ["tip"], 1, device)
    allocate = kinematics.Kinematics.create_workspace
    allocations = 0

    def count_allocations(
        kin: kinematics.Kinematics, *, initialize: bool = True
    ) -> kinematics.Kinematics:
        nonlocal allocations
        allocations += 1
        return allocate(kin, initialize=initialize)

    monkeypatch.setattr(kinematics.Kinematics, "create_workspace", count_allocations)
    saved = []
    for values in ((0.2, 0.3), (0.9, -0.7), (-0.4, 0.8)):
        q = torch.tensor([values], device=device, requires_grad=True)
        x, jac = taskmap(q, None)
        gradient = torch.autograd.grad(x.sum() + jac.sum(), q)[0]
        saved.append((q, x.detach(), jac.detach(), gradient))
        del x, jac
        gc.collect()
    assert allocations == 1
    for q, x, jac, gradient in saved:
        expected_x, expected_jac = planar_position(q), planar_jacobian(q)
        expected_gradient = torch.autograd.grad(expected_x.sum() + expected_jac.sum(), q)[0]
        torch.testing.assert_close(x, expected_x)
        torch.testing.assert_close(jac, expected_jac)
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
@pytest.mark.parametrize("batch_size", (1, 64))
@pytest.mark.parametrize("loss_kind", ("position", "jacobian", "both"))
def test_captured_fk_forward_and_backward_follow_changed_inputs(
    batch_size: int, loss_kind: str
) -> None:
    wp.init()
    taskmap = RobotFrameOriginsTaskMap(URDF, ["tip"], batch_size, "cuda:0")
    q = torch.tensor([[0.2, 0.3]], device="cuda:0").repeat(batch_size, 1).requires_grad_()
    weights = torch.tensor([[1.0, 0.4, 0.0]], device="cuda:0")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def loss(position: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
        if loss_kind == "position":
            return (position * weights).sum()
        if loss_kind == "jacobian":
            return jacobian.sum()
        return (position * weights).sum() + jacobian.sum()

    def forward_backward() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        position, jacobian = taskmap(q, None)
        gradient = torch.autograd.grad(loss(position, jacobian), q)[0]
        return position, jacobian, gradient

    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        for _ in range(3):
            forward_backward()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            position, jacobian, gradient = forward_backward()

        generator = torch.Generator(device="cuda:0").manual_seed(42)
        inputs = [
            q.detach().clone(),
            torch.empty_like(q).uniform_(-0.4, 0.4, generator=generator),
            torch.empty_like(q).uniform_(-0.3, 0.6, generator=generator),
            q.detach().clone(),
        ]
        snapshots = []
        for values in inputs:
            with torch.no_grad():
                q.copy_(values)
            graph.replay()
            stream.synchronize()
            observed = tuple(tensor.detach().clone() for tensor in (position, jacobian, gradient))
            reference_q = values.detach().clone().requires_grad_()
            expected_position = planar_position(reference_q)
            expected_jacobian = planar_jacobian(reference_q)
            expected_gradient = torch.autograd.grad(
                loss(expected_position, expected_jacobian), reference_q
            )[0]
            for actual, expected in zip(
                observed, (expected_position, expected_jacobian, expected_gradient), strict=True
            ):
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            # Replays must reset adjoints instead of accumulating earlier gradients.
            graph.replay()
            stream.synchronize()
            for actual, previous in zip((position, jacobian, gradient), observed, strict=True):
                torch.testing.assert_close(actual, previous, rtol=0, atol=0)
            snapshots.append(observed)

        assert not torch.equal(snapshots[0][2], snapshots[1][2])
        for first, last in zip(snapshots[0], snapshots[-1], strict=True):
            torch.testing.assert_close(first, last, rtol=0, atol=0)
        assert q.grad is None
        stream.synchronize()


@pytest.mark.parametrize("initialize", (True, False))
def test_fk_backward_preserves_seeds_and_initializes_dirty_adjoints(
    device: str, initialize: bool
) -> None:
    wp.init()
    model = kinematics.Kinematics(URDF, 1, False, device=device)
    workspace = model.create_workspace(initialize=initialize)
    if not initialize:
        # Capture may reuse dirty graph-pool storage: no output or adjoint may
        # depend on the allocator returning zeros.
        for array in (
            workspace.batch_link_transforms,
            workspace.batch_joint_axes,
            workspace.batch_link_jacobians,
        ):
            with torch.no_grad():
                wp.to_torch(array).fill_(float("nan"))
                wp.to_torch(array.grad).fill_(float("nan"))
    q = torch.tensor([[0.2, 0.3]], device=device, requires_grad=True)
    transforms, jacobian = RobotKinematics.apply(q, workspace)
    tip = model.get_link_index("tip")
    transform_seed = torch.zeros_like(transforms)
    jacobian_seed = torch.zeros_like(jacobian)
    transform_seed[:, tip, :3] = 1
    jacobian_seed[:, tip] = 1
    saved_seeds = transform_seed.clone(), jacobian_seed.clone()
    expected = torch.autograd.grad(planar_position(q).sum() + planar_jacobian(q).sum(), q)[0]
    results = []
    for _ in range(2):
        results.append(
            torch.autograd.grad(
                (transforms, jacobian), q, (transform_seed, jacobian_seed), retain_graph=True
            )[0]
        )
        for seed, saved in zip((transform_seed, jacobian_seed), saved_seeds, strict=True):
            torch.testing.assert_close(seed, saved, rtol=0, atol=0)
    for gradient in results:
        torch.testing.assert_close(gradient, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(transforms[:, tip, :3], planar_position(q))
    torch.testing.assert_close(jacobian[:, tip].transpose(1, 2), planar_jacobian(q))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
def test_eager_fk_workspaces_are_reused_only_on_their_original_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wp.init()
    taskmap = RobotFrameOriginsTaskMap(URDF, ["tip"], 1, "cuda:0")
    allocate = kinematics.Kinematics.create_workspace
    workspaces = []

    def record_workspace(
        kin: kinematics.Kinematics, *, initialize: bool = True
    ) -> kinematics.Kinematics:
        workspace = allocate(kin, initialize=initialize)
        workspaces.append(weakref.ref(workspace))
        return workspace

    monkeypatch.setattr(kinematics.Kinematics, "create_workspace", record_workspace)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    results = []
    for stream in (*streams, *streams):
        with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
            q = torch.tensor([[0.2, 0.3]], device="cuda:0", requires_grad=True)
            x, jac = taskmap(q, None)
            gradient = torch.autograd.grad(x.sum() + jac.sum(), q)[0]
            results.append((q, gradient))
            del x, jac
            gc.collect()
    torch.cuda.synchronize()
    assert len(workspaces) == 2
    for q, gradient in results:
        expected = torch.autograd.grad(planar_position(q).sum() + planar_jacobian(q).sum(), q)[0]
        torch.testing.assert_close(gradient, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_captured_fk_storage_survives_released_contexts_and_interleaved_calls() -> None:
    wp.init()
    taskmap = RobotFrameOriginsTaskMap(URDF, ["tip"], 1, "cuda:0")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def evaluate(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, jac = taskmap(q, None)
        gradient = torch.autograd.grad(x.sum() + jac.sum(), q)[0]
        # Drop the Python autograd graph; CUDA graph storage must remain private.
        return x.detach(), jac.detach(), gradient

    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        captures = []
        for values in ((0.2, 0.3), (-0.4, 0.7)):
            q = torch.tensor([values], device="cuda:0", requires_grad=True)
            for _ in range(3):
                evaluate(q)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = evaluate(q)
            captures.append((graph, q, outputs))
            gc.collect()
        for index in (0, 1, 0, 1):
            eager_q = torch.tensor([[0.9, -0.5]], device="cuda:0", requires_grad=True)
            evaluate(eager_q)
            graph, q, outputs = captures[index]
            with torch.no_grad():
                q.add_(0.1)
            graph.replay()
            expected_x, expected_jac = planar_position(q), planar_jacobian(q)
            expected_gradient = torch.autograd.grad(expected_x.sum() + expected_jac.sum(), q)[0]
            stream.synchronize()
            for actual, expected in zip(
                outputs, (expected_x, expected_jac, expected_gradient), strict=True
            ):
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
