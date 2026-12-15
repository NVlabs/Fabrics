"""Full fabric outputs against unoptimized goldens, plus fresh-input CUDA graph replay."""

import os
from collections.abc import Iterator

import pytest
import torch
import warp as wp

from fabrics_sim.prod.kinematics import Kinematics
from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotFrameOriginsTaskMap
from tests.fabric_step_utils import (
    MODES,
    OUTPUTS,
    PROBES,
    ROBOTS,
    FabricStepProbe,
    assert_same_bits,
    assert_step_matches,
    fabric_runtime,
    load_arrays,
    saved_inputs,
    validate_reference_runtime,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA, no Isaac Sim")


@pytest.fixture(scope="module", params=ROBOTS)
def probe(request: pytest.FixtureRequest) -> Iterator[FabricStepProbe]:
    device = os.environ.get("FABRICS_SIM_TEST_DEVICE", "cuda:0")
    if not device.startswith("cuda"):
        pytest.skip("fabric step probes require a CUDA test device")
    with fabric_runtime(device):
        yield FabricStepProbe(request.param, device)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("execution", ("eager", "captured"))
def test_fabric_step_matches_unoptimized_golden(
    probe: FabricStepProbe, mode: str, execution: str
) -> None:
    validate_reference_runtime(probe.device)
    robot = probe.robot
    arrays = load_arrays(robot)
    probe.fabric.set_action_mode(mode)
    probe.load_inputs(saved_inputs(arrays, 0, probe.device))
    if execution == "captured":
        graph, captured_outputs = probe.capture()
    for index, state in enumerate(PROBES):
        # These writes occur after capture, so warmup-frozen FK or target buffers fail.
        probe.load_inputs(saved_inputs(arrays, index, probe.device))
        if execution == "captured":
            graph.replay()
            outputs = captured_outputs
        else:
            outputs = probe.eager()
        expected = {
            name: torch.from_numpy(arrays[f"{mode}.{index}.{name}"]).to(probe.device)
            for name in OUTPUTS
        }
        assert_step_matches(
            outputs,
            expected,
            f"{robot}/{mode}/{execution}/{state}",
            bitwise=os.environ.get("FABRICS_SIM_TEST_BITWISE") == "1",
        )


@pytest.fixture(scope="module", params=ROBOTS)
def differentiable_probe(request: pytest.FixtureRequest) -> Iterator[FabricStepProbe]:
    device = os.environ.get("FABRICS_SIM_TEST_DEVICE", "cuda:0")
    if not device.startswith("cuda"):
        pytest.skip("fabric step probes require a CUDA test device")
    with fabric_runtime(device):
        yield FabricStepProbe(request.param, device, graph_capturable=False)


@pytest.mark.parametrize("mode", MODES)
def test_differentiable_fabric_matches_unoptimized_golden(
    differentiable_probe: FabricStepProbe, mode: str
) -> None:
    probe = differentiable_probe
    validate_reference_runtime(probe.device)
    arrays = load_arrays(probe.robot)
    probe.fabric.set_action_mode(mode)
    for index, state in enumerate(PROBES):
        probe.load_inputs(saved_inputs(arrays, index, probe.device))
        expected = {
            name: torch.from_numpy(arrays[f"differentiable.{mode}.{index}.{name}"]).to(probe.device)
            for name in OUTPUTS
        }
        assert_step_matches(
            probe.eager(),
            expected,
            f"{probe.robot}/{mode}/differentiable/{state}",
            bitwise=os.environ.get("FABRICS_SIM_TEST_BITWISE") == "1",
        )


@pytest.mark.parametrize("mode", MODES)
def test_captured_fabric_tracks_fresh_inputs(probe: FabricStepProbe, mode: str) -> None:
    robot = probe.robot
    arrays = load_arrays(robot)
    probe.fabric.set_action_mode(mode)
    probe.load_inputs(saved_inputs(arrays, 0, probe.device))
    graph, outputs = probe.capture()
    snapshots = []
    for index in range(len(PROBES)):
        probe.load_inputs(saved_inputs(arrays, index, probe.device))
        graph.replay()
        snapshots.append({name: value.clone() for name, value in outputs.items()})
    for index, actual in enumerate(snapshots):
        probe.load_inputs(saved_inputs(arrays, index, probe.device))
        expected = probe.eager()
        assert_step_matches(
            actual, expected, f"{robot}/{mode}/{PROBES[index]}/replay_vs_eager", bitwise=False
        )
    assert not torch.equal(snapshots[0]["metric"], snapshots[1]["metric"])


def test_shared_fk_is_bitwise_exact_and_saves_evaluations(
    probe: FabricStepProbe, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fabrics_sim.taskmaps.robot_frame_origins_taskmap import (
        begin_fk_pool_step,
        end_fk_pool_step,
    )

    maps = [
        container.taskmap
        for container in probe.fabric.taskmap_containers.values()
        if isinstance(container.taskmap, RobotFrameOriginsTaskMap)
    ]
    assert maps
    probe.load_inputs(saved_inputs(load_arrays(probe.robot), 1, probe.device))
    original_eval = Kinematics.eval
    calls = 0

    def count_eval(
        kin: Kinematics,
        batch_q: wp.array,
        batch_qd: wp.array | None = None,
        jacobians: bool = False,
        thread_across_links: bool | None = None,
    ) -> None:
        nonlocal calls
        calls += 1
        original_eval(kin, batch_q, batch_qd, jacobians, thread_across_links)

    monkeypatch.setattr(Kinematics, "eval", count_eval)

    def evaluate(disable: bool) -> list[torch.Tensor]:
        monkeypatch.setenv("FABRICS_SIM_DISABLE_FK_POOL", "1" if disable else "0")
        values = []
        begin_fk_pool_step()
        try:
            for _ in range(2):
                for taskmap in maps:
                    values.extend(value.clone() for value in taskmap(probe.q, None))
        finally:
            end_fk_pool_step()
        return values

    expected = evaluate(disable=True)
    fresh_calls = calls
    calls = 0
    actual = evaluate(disable=False)
    assert 0 < calls < fresh_calls
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        assert_same_bits(got, want, f"{probe.robot}/shared_fk/{index}")


@wp.kernel
def _write_joint_positions(
    source: wp.array2d(dtype=float), target: wp.array2d(dtype=float)
) -> None:
    row, col = wp.tid()
    target[row, col] = source[row, col]


def test_external_fk_queries_see_warp_writes(
    probe: FabricStepProbe, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Warp writes do not bump Torch's version counter; outside-step results must stay fresh."""
    arrays = load_arrays(probe.robot)
    taskmap = probe.fabric.get_taskmap("body_points")
    monkeypatch.setenv("FABRICS_SIM_DISABLE_FK_POOL", "0")
    probe.load_inputs(saved_inputs(arrays, 0, probe.device))
    before = taskmap(probe.q, None)[0].clone()
    new_q = saved_inputs(arrays, 1, probe.device)["q"]
    wp.launch(
        _write_joint_positions,
        dim=tuple(probe.q.shape),
        inputs=[wp.from_torch(new_q), wp.from_torch(probe.q)],
        device=probe.device,
    )
    actual = tuple(value.clone() for value in taskmap(probe.q, None))
    monkeypatch.setenv("FABRICS_SIM_DISABLE_FK_POOL", "1")
    expected = taskmap(new_q, None)
    assert not torch.equal(before, expected[0])
    for got, want in zip(actual, expected, strict=True):
        assert_same_bits(got, want, f"{probe.robot}/external_fk_after_warp_write")


@pytest.mark.parametrize("in_step", (False, True))
def test_fk_recovers_after_repeated_exceptions(
    probe: FabricStepProbe, monkeypatch: pytest.MonkeyPatch, in_step: bool
) -> None:
    from fabrics_sim.taskmaps.robot_frame_origins_taskmap import (
        begin_fk_pool_step,
        end_fk_pool_step,
    )

    taskmap = probe.fabric.get_taskmap("body_points")
    expected = tuple(value.clone() for value in taskmap(probe.q, None))

    def fail_eval(kin: Kinematics, batch_q: wp.array, *, jacobians: bool) -> None:
        raise RuntimeError("injected FK failure")

    with monkeypatch.context() as patch:
        patch.setattr(Kinematics, "eval", fail_eval)
        if in_step:
            begin_fk_pool_step()
        try:
            for _ in range(5):
                with pytest.raises(RuntimeError, match="injected FK failure"):
                    taskmap(probe.q, None)
        finally:
            if in_step:
                end_fk_pool_step()
    actual = taskmap(probe.q, None)
    for got, want in zip(actual, expected, strict=True):
        assert_same_bits(got, want, f"{probe.robot}/fk_after_exception")


def test_fk_accepts_inference_tensors(probe: FabricStepProbe) -> None:
    from fabrics_sim.taskmaps.robot_frame_origins_taskmap import (
        begin_fk_pool_step,
        end_fk_pool_step,
    )

    taskmap = probe.fabric.get_taskmap("body_points")
    arrays = load_arrays(probe.robot)
    inputs = [saved_inputs(arrays, i, probe.device)["q"] for i in range(2)]
    expected = [tuple(value.clone() for value in taskmap(q, None)) for q in inputs]
    with torch.inference_mode():
        q = inputs[0].clone()
        begin_fk_pool_step()
        try:
            for source, reference in zip(inputs, expected, strict=True):
                q.copy_(source)
                for got, want in zip(taskmap(q, None), reference, strict=True):
                    assert_same_bits(got, want, f"{probe.robot}/inference_fk")
        finally:
            end_fk_pool_step()


def test_independent_fabrics_can_replay_on_separate_streams() -> None:
    device = os.environ.get("FABRICS_SIM_TEST_DEVICE", "cuda:0")
    if not device.startswith("cuda"):
        pytest.skip("fabric step probes require a CUDA test device")
    with fabric_runtime(device):
        probes = [FabricStepProbe("franka", device) for _ in range(2)]
        arrays = load_arrays("franka")
        graphs = []
        outputs = []
        expected = []
        for index, current in enumerate(probes):
            current.fabric.set_action_mode("arm_pose_other_cspace_pos")
            current.load_inputs(saved_inputs(arrays, index + 1, device))
            graph, result = current.capture()
            graph.replay()
            graphs.append(graph)
            outputs.append(result)
            expected.append({name: value.clone() for name, value in result.items()})
        caller = torch.cuda.current_stream(device)
        streams = [torch.cuda.Stream(device=device) for _ in probes]
        for stream in streams:
            stream.wait_stream(caller)
        for _ in range(10):
            for graph, stream in zip(graphs, streams, strict=True):
                with torch.cuda.stream(stream):
                    graph.replay()
            for stream in streams:
                caller.wait_stream(stream)
            for actual, reference in zip(outputs, expected, strict=True):
                assert_step_matches(actual, reference, "concurrent_fabrics", bitwise=False)
