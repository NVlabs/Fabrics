import importlib.util
import math
from pathlib import Path

import pytest

_path = Path(__file__).resolve().parents[1] / "examples/isaac_sinusoidal_tracking_example.py"
_spec = importlib.util.spec_from_file_location("sinusoidal_example", _path)
_example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_example)


def test_default_center_preserves_initial_pose_for_asymmetric_limits():
    profile = {"lower": -0.5236, "upper": 2.9671, "center": 1.22175}
    center, amplitude, phase, start = _example._single_joint_sine_parameters(
        0.0, profile, "default", 0.15
    )
    assert center == 0.0
    assert amplitude == pytest.approx(0.5236 * 0.15)
    assert start == 0.0
    assert center + amplitude * math.sin(phase) == pytest.approx(start)


def test_midpoint_sweep_warms_up_to_its_actual_first_target():
    profile = {"lower": -0.5236, "upper": 2.9671, "center": 1.22175}
    center, amplitude, phase, start = _example._single_joint_sine_parameters(
        0.0, profile, "midpoint", 0.15
    )
    assert center == profile["center"]
    assert start == pytest.approx(center - amplitude)
    assert center + amplitude * math.sin(phase) == pytest.approx(start)


def test_full_midpoint_sweep_still_starts_at_default_and_reaches_limits():
    profile = {"lower": -0.5236, "upper": 2.9671, "center": 1.22175}
    center, amplitude, phase, start = _example._single_joint_sine_parameters(
        0.0, profile, "midpoint", 1.0
    )
    assert center - amplitude == pytest.approx(profile["lower"])
    assert center + amplitude == pytest.approx(profile["upper"])
    assert start == pytest.approx(0.0)
    assert center + amplitude * math.sin(phase) == pytest.approx(start)
