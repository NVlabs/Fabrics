"""The PhysX runner's fixed-base reset probe reports a blown-up root as failed drift, and its
command line refuses a probe without a drift bound or a bound without a probe."""

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "physics_tracking_runner", ROOT / "tests/isaac_physics_tracking_runner.py"
)
_runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_runner)

DEFAULT_ROOT_POSE = torch.tensor([[0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]])


class _Recorder:
    """Accepts any write or step call and ignores it."""

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _drift_with_root_at(root_position: list[float]) -> float:
    robot = _Recorder()
    robot.data = SimpleNamespace(
        default_root_pose=DEFAULT_ROOT_POSE, root_pos_w=torch.tensor([root_position])
    )
    robot.actuators = SimpleNamespace(target_command=_Recorder())
    args = SimpleNamespace(device="cpu", num_resets=2, reset_steps=3, physics_dt=1.0 / 240.0)
    return _runner._root_drift_across_resets(
        _Recorder(), robot, args, torch.zeros((1, 8)), torch.tensor([0])
    )


def test_a_root_at_its_default_position_has_no_drift() -> None:
    assert _drift_with_root_at([0.0, 0.0, 0.5]) == 0.0


def test_a_moved_root_reports_its_distance() -> None:
    assert _drift_with_root_at([0.3, 0.0, 0.9]) == pytest.approx(0.5)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_non_finite_root_fails_the_drift_bound(value: float) -> None:
    drift = _drift_with_root_at([value, 0.0, 0.5])
    assert drift == math.inf
    assert not drift <= 0.001


def _parse_runner_args(monkeypatch: pytest.MonkeyPatch, *flags: str) -> SimpleNamespace:
    """Run the runner's argument parsing on the given flags, without Isaac Lab's launcher flags."""
    monkeypatch.setattr(_runner, "add_fabrics_isaaclab_args", lambda parser: None)
    monkeypatch.setattr(
        sys, "argv", ["isaac_physics_tracking_runner.py", "--robot", "droid_fr3", *flags]
    )
    return _runner._parse_args()


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        pytest.param(
            ("--max_root_drift", "0.01"),
            "--max_root_drift needs --num_resets > 0",
            id="drift_bound_without_resets",
        ),
        pytest.param(
            ("--max_root_drift", "0.01", "--num_resets", "0"),
            "--max_root_drift needs --num_resets > 0",
            id="drift_bound_with_zero_resets",
        ),
        pytest.param(
            ("--num_resets", "2"),
            "--num_resets needs --max_root_drift",
            id="resets_without_drift_bound",
        ),
    ],
)
def test_a_reset_probe_without_its_drift_bound_or_the_reverse_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: tuple[str, ...],
    message: str,
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        _parse_runner_args(monkeypatch, *flags)
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flags", "num_resets", "max_root_drift"),
    [
        pytest.param((), 0, None, id="no_probe"),
        pytest.param(
            ("--num_resets", "2", "--max_root_drift", "0.01"), 2, 0.01, id="probe_and_bound"
        ),
    ],
)
def test_a_consistent_reset_probe_request_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
    num_resets: int,
    max_root_drift: float | None,
) -> None:
    args = _parse_runner_args(monkeypatch, *flags)
    assert args.num_resets == num_resets
    assert args.max_root_drift == max_root_drift
