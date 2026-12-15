"""Frame conversion tests without booting Kit."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from fabrics_sim.visualization.isaaclab_robot_runtime import IsaacLabRobotRuntime


def test_invalid_asset_variant_fails_before_simulator_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pxr import Usd, UsdGeom

    path = tmp_path / "robot.usda"
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/robot").GetPrim()
    stage.SetDefaultPrim(root)
    for name, selection in (("baseFixture", "fixed"), ("Physics", "physx")):
        variants = root.GetVariantSets().AddVariantSet(name)
        variants.AddVariant(selection)
        variants.SetVariantSelection(selection)
    stage.GetRootLayer().Save()
    monkeypatch.setitem(sys.modules, "isaaclab.sim", None)
    with pytest.raises(ValueError, match="has no variant set 'handConfiguration'"):
        IsaacLabRobotRuntime(
            "unused",
            "unused",
            1,
            "cpu",
            None,
            0,
            [],
            robot_usd_path=path,
            asset_tree="fixture",
            root_mode="fixed",
            simulation_app=SimpleNamespace(),
            usd_variants={"handConfiguration": "no_hands"},
        )


@pytest.mark.parametrize(
    "running,requested,viewer_active,expected",
    [
        (True, False, True, False),
        (False, False, True, True),
        (True, True, True, True),
        (True, False, False, True),
    ],
)
def test_exit_follows_application_close_and_keyboard_request(
    running: bool, requested: bool, viewer_active: bool, expected: bool
) -> None:
    runtime = IsaacLabRobotRuntime.__new__(IsaacLabRobotRuntime)
    runtime.simulation_app = SimpleNamespace(is_running=lambda: running)
    runtime.viewer_enabled = True
    runtime.simulation_context = SimpleNamespace(
        visualizers=[SimpleNamespace(is_running=lambda: viewer_active)]
    )
    runtime._exit_requested = requested
    assert runtime.should_exit() is expected


@pytest.mark.parametrize("viewer_enabled", [False, True])
def test_exit_after_last_viewer_is_removed_respects_headless_mode(viewer_enabled: bool) -> None:
    runtime = IsaacLabRobotRuntime.__new__(IsaacLabRobotRuntime)
    runtime.simulation_app = SimpleNamespace(is_running=lambda: True)
    runtime.simulation_context = SimpleNamespace(visualizers=[])
    runtime.viewer_enabled = viewer_enabled
    runtime._exit_requested = False
    assert runtime.should_exit() is viewer_enabled


@pytest.mark.parametrize("visualizers", [[], ["newton_gl"], ["newton_rtx"]])
def test_non_kit_viewers_do_not_import_kit_keyboard(
    visualizers: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = IsaacLabRobotRuntime.__new__(IsaacLabRobotRuntime)
    runtime.viewer_enabled = bool(visualizers)
    runtime.simulation_context = SimpleNamespace(resolve_visualizer_types=lambda: visualizers)
    runtime._keyboard_subscription = None
    monkeypatch.setitem(sys.modules, "omni.appwindow", None)
    runtime._subscribe_to_keyboard()
    assert runtime._keyboard_subscription is None


def test_object_pose_handle_moves_the_collision_body() -> None:
    from fabrics_sim.visualization.isaaclab_robot_runtime import _RigidObjectPoseHandle

    writes = []
    body = SimpleNamespace(
        device="cpu", write_root_pose_to_sim_index=lambda **kw: writes.append(kw)
    )
    handle = _RigidObjectPoseHandle(body, env_index=1)
    handle.set_world_pose(torch.tensor([2.0, 3.0, 4.0]), torch.tensor([0.0, 0.0, 1.0, 0.0]))
    assert len(writes) == 1
    torch.testing.assert_close(writes[0]["env_ids"], torch.tensor([1]))
    torch.testing.assert_close(
        writes[0]["root_pose"], torch.tensor([[2.0, 3.0, 4.0, 0.0, 0.0, 1.0, 0.0]])
    )


def test_joint_states_preserve_fabric_order_and_unmodeled_slots() -> None:
    runtime = IsaacLabRobotRuntime.__new__(IsaacLabRobotRuntime)
    runtime.device = "cpu"
    runtime.batch_size = 2
    runtime.fabric_joint_names = ["a", "virtual", "b", "c"]
    runtime.joint_indices = [2, 0, 3]
    runtime._has_base_controller = False
    positions = torch.tensor([[30.0, 10.0, 20.0], [3.0, 1.0, 2.0]])
    velocities = positions + 0.5
    runtime.robot = SimpleNamespace(
        data=SimpleNamespace(
            joint_pos=SimpleNamespace(torch=positions),
            joint_vel=SimpleNamespace(torch=velocities),
        )
    )
    q, qd = runtime.get_joint_state()
    torch.testing.assert_close(q, torch.tensor([[10.0, 0.0, 30.0, 20.0], [1.0, 0.0, 3.0, 2.0]]))
    torch.testing.assert_close(qd, torch.tensor([[10.5, 0.0, 30.5, 20.5], [1.5, 0.0, 3.5, 2.5]]))


@pytest.mark.parametrize("root_mode", ("fixed", "floating"))
def test_debug_frames_follow_each_environment_and_floating_root(root_mode: str) -> None:
    runtime = IsaacLabRobotRuntime.__new__(IsaacLabRobotRuntime)
    runtime.device = "cpu"
    runtime.batch_size = 2
    runtime.root_mode = root_mode
    runtime.robot_base_positions = torch.tensor([[2.0, 0.0, 0.5], [-2.0, 0.0, 0.5]])
    quarter_turn = math.sqrt(0.5)
    runtime.robot = SimpleNamespace(
        data=SimpleNamespace(
            root_state_w=torch.tensor(
                [
                    [3.0, 1.0, 0.8, 0.0, 0.0, quarter_turn, quarter_turn],
                    [-3.0, -1.0, 0.9, 0.0, 0.0, -quarter_turn, quarter_turn],
                ]
            )
        )
    )
    origins = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    rotations = torch.eye(3).repeat(2, 1, 1)

    world_origins, world_rotations = runtime.root_space_frames_to_world(origins, rotations)
    world_points = runtime.root_space_points_to_world(origins, num_spheres=1)

    if root_mode == "fixed":
        expected_origins = torch.tensor([[3.0, 0.0, 0.5], [-1.0, 0.0, 0.5]])
        expected_rotations = rotations
    else:
        expected_origins = torch.tensor([[3.0, 2.0, 0.8], [-3.0, -2.0, 0.9]])
        expected_rotations = torch.tensor(
            [
                [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            ]
        )
    torch.testing.assert_close(world_origins, expected_origins)
    torch.testing.assert_close(world_points, expected_origins)
    torch.testing.assert_close(world_rotations, expected_rotations)


def _recording_runtime() -> tuple[IsaacLabRobotRuntime, list[tuple[str, torch.Tensor | None]]]:
    from unittest.mock import Mock

    runtime = IsaacLabRobotRuntime.__new__(IsaacLabRobotRuntime)
    runtime.device = "cpu"
    runtime.batch_size = 1
    runtime.mode = "physics"
    runtime.root_mode = "floating"
    runtime.fabric_joint_names = ["x", "y", "yaw", "arm"]
    runtime.base_indices = [0, 1, 2]
    runtime.joint_indices = [3]
    runtime._has_base_controller = True
    runtime.base_pd_kv_lin = 10.0
    runtime.base_pd_kv_ang = 2.0
    runtime._substeps_per_control = 2
    runtime._physics_dt = 0.01
    runtime._wrench_body_ids = [0]
    runtime._zero_joint_effort = torch.zeros(1, 1)
    runtime._zero_root_velocity = torch.zeros(1, 6)
    runtime._fixed_root_state = torch.tensor(
        [[2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
    )
    runtime.robot_base_positions = runtime._fixed_root_state[:, :3]
    events = []
    force = torch.zeros(1, 1, 3)

    def set_wrench(
        *, forces: torch.Tensor, torques: torch.Tensor, body_ids: list[int], is_global: bool
    ) -> None:
        force.copy_(forces)

    def simulate(*, render: bool) -> None:
        events.append(("step", None))
        runtime.robot.data.root_state_w[:, 7] += 0.25

    runtime.robot = Mock()
    runtime.robot.data.root_state_w = runtime._fixed_root_state.clone()
    runtime.robot.permanent_wrench_composer.set_forces_and_torques.side_effect = set_wrench
    runtime.robot.write_data_to_sim.side_effect = lambda: events.append(("submit", force.clone()))
    runtime.robot.write_root_link_state_to_sim.side_effect = lambda state: events.append(
        ("root", state.clone())
    )
    runtime.simulation_context = SimpleNamespace(step=simulate)
    return runtime, events


def test_current_wrench_is_submitted_before_every_physics_substep() -> None:
    runtime, events = _recording_runtime()
    runtime.step(torch.zeros(1, 4), None, torch.tensor([[1.0, 0.0, 0.0]]), render=False)
    assert [name for name, _ in events] == ["submit", "step", "submit", "step"]
    torch.testing.assert_close(events[0][1], torch.tensor([[[10.0, 0.0, 0.0]]]))
    torch.testing.assert_close(events[2][1], torch.tensor([[[7.5, 0.0, 0.0]]]))


@pytest.mark.parametrize("modeled_base", [False, True])
def test_kinematic_base_motion_has_one_representation(modeled_base: bool) -> None:
    runtime, events = _recording_runtime()
    runtime.joint_indices = [0, 1, 2, 3] if modeled_base else [3]
    q = torch.tensor([[1.0, 2.0, 0.3, 0.4]])
    runtime._write_kinematic_state(
        q, q[:, runtime.joint_indices], torch.zeros_like(q[:, runtime.joint_indices]), [0, 1, 2]
    )
    roots = [value for name, value in events if name == "root"]
    expected = runtime._fixed_root_state[:, :2] + (0 if modeled_base else q[:, :2])
    torch.testing.assert_close(roots[-1][:, :2], expected)


def test_joint_readback_retains_modeled_base_coordinates() -> None:
    runtime, _ = _recording_runtime()
    runtime.joint_indices = [0, 1, 2, 3]
    positions = torch.tensor([[1.0, 2.0, 0.3, 0.4]])
    runtime.robot.data.joint_pos = SimpleNamespace(torch=positions)
    runtime.robot.data.joint_vel = SimpleNamespace(torch=torch.zeros_like(positions))
    q, qd = runtime.get_joint_state()
    torch.testing.assert_close(q, positions)
    torch.testing.assert_close(qd, torch.zeros_like(positions))


def test_reset_restores_authored_pose_and_zero_velocity_after_warmup() -> None:
    runtime, events = _recording_runtime()
    runtime.robot.data.root_state_w[:, :3] += 0.2
    intended = torch.tensor([[0.4]])
    runtime._reset_articulation_state(intended, torch.zeros_like(intended))
    torch.testing.assert_close(events[0][1], runtime._fixed_root_state)
    q, qd = runtime.robot.write_joint_state_to_sim.call_args.args
    torch.testing.assert_close(q, intended)
    assert qd.count_nonzero() == 0
    runtime.robot.update.assert_called_once_with(runtime._physics_dt)


def test_headless_kit_does_not_require_window_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = IsaacLabRobotRuntime.__new__(IsaacLabRobotRuntime)
    runtime.viewer_enabled = True
    runtime.simulation_context = SimpleNamespace(resolve_visualizer_types=lambda: ["kit"])
    runtime._keyboard_subscription = None
    manager = SimpleNamespace(is_extension_enabled=lambda name: False)
    app = SimpleNamespace(get_extension_manager=lambda: manager)
    monkeypatch.setitem(sys.modules, "omni.kit.app", SimpleNamespace(get_app=lambda: app))
    monkeypatch.setitem(sys.modules, "omni.appwindow", None)
    runtime._subscribe_to_keyboard()
    assert runtime._keyboard_subscription is None
