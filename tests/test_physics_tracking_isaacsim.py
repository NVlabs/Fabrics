"""Full-physics PhysX PD tracking regressions for configured robots."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACKING_PARAMS = {
    "max_joint_tracking_rms": "0.02",
    "max_joint_tracking_max": "0.10",
    "max_random_delta": "0.25",
    "target_settle_time": "1.0",
    "target_measure_time": "0.5",
    "target_range_fraction": "0.25",
    "random_seed": "7",
}
PHYSX_TRACKING_CASES = (
    pytest.param("franka", {}, id="franka-random-position-targets"),
    pytest.param("kuka_allegro", {}, id="kuka-allegro-random-position-targets"),
    pytest.param("droid", {}, id="droid-random-position-targets"),
    pytest.param(
        "rizon4s_sharpa",
        {
            "max_joint_tracking_rms": "0.03",
            "max_joint_tracking_max": "0.20",
        },
        id="rizon4s-sharpa-random-position-targets",
    ),
)
FATAL_LOG_PATTERNS = (
    "Traceback",
    "FileNotFoundError",
    "ModuleNotFoundError",
    "PhysX PD tracking assertion failed",
    "Segmentation fault",
)

# The runtime supplies both q and qd to its drives. Match that contract for
# continuous trajectories; zero velocity targets instead oppose the commanded
# motion and produce damping-dependent lag (notably on the Kuka wrist).
SINUSOIDAL_TRACKING_DEFAULTS = {
    "duration_per_joint": "7.0",  # ~1 full cycle at 0.15 Hz
    "frequency": "0.15",  # slow sweep: low inertial tracking demand
    "amplitude_fraction": "0.15",  # gentle mid-range oscillation
    "warmup_time": "1.5",  # settle the ramp-to-center transient
    "base_mode": "fixed",  # pin the base for clean per-joint isolation
    "max_joint_tracking_rms": "0.07",
    "max_joint_tracking_max": "0.25",
}
SINUSOIDAL_TRACKING_CASES = (
    pytest.param("franka", {}, id="franka-sinusoidal-per-joint"),
    pytest.param("kuka_allegro", {}, id="kuka-allegro-sinusoidal-per-joint"),
    pytest.param("droid", {}, id="droid-sinusoidal-per-joint"),
    pytest.param(
        "rizon4s_sharpa",
        {},
        id="rizon4s-sharpa-sinusoidal-per-joint",
    ),
)


def _env():
    env = os.environ.copy()
    env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    env.setdefault("PYTHONUNBUFFERED", "1")
    pythonpath = str(ROOT / "src")
    if env.get("PYTHONPATH"):
        pythonpath = pythonpath + os.pathsep + env["PYTHONPATH"]
    env["PYTHONPATH"] = pythonpath
    return env


def _tracking_params(overrides):
    return {**DEFAULT_TRACKING_PARAMS, **overrides}


def _command(robot_name, result_path, params):
    return [
        sys.executable,
        str(ROOT / "tests" / "isaac_physics_tracking_runner.py"),
        "--robot",
        robot_name,
        "--total_time",
        "2.0",
        "--tracking_skip_time",
        "0.5",
        "--num_random_targets",
        "3",
        "--target_settle_time",
        params["target_settle_time"],
        "--target_measure_time",
        params["target_measure_time"],
        "--target_range_fraction",
        params["target_range_fraction"],
        "--max_random_delta",
        params["max_random_delta"],
        "--random_seed",
        params["random_seed"],
        "--max_joint_tracking_rms",
        params["max_joint_tracking_rms"],
        "--max_joint_tracking_max",
        params["max_joint_tracking_max"],
        "--result_path",
        str(result_path),
    ]


# Robots whose fixed base must stay where it spawns across environment resets, with the base
# raised as on a bench.
FIXED_BASE_RESET_CASES = (pytest.param("droid_fr3", id="droid-fr3-elevated-resets"),)


def _fixed_base_reset_command(robot_name, result_path):
    return [
        sys.executable,
        str(ROOT / "tests" / "isaac_physics_tracking_runner.py"),
        "--robot",
        robot_name,
        "--total_time",
        "0.5",
        "--tracking_skip_time",
        "0.5",
        "--base_height",
        "0.5",
        "--num_resets",
        "3",
        "--reset_steps",
        "240",
        "--max_root_drift",
        "0.001",
        "--result_path",
        str(result_path),
    ]


@pytest.mark.parametrize(("robot_name", "param_overrides"), PHYSX_TRACKING_CASES)
def test_physx_pd_tracks_random_position_targets(robot_name, param_overrides, tmp_path):
    result_path = tmp_path / f"{robot_name}_physx_tracking.json"
    params = _tracking_params(param_overrides)
    cmd = _command(robot_name, result_path, params)
    completed = subprocess.run(
        cmd,
        cwd=ROOT,
        env=_env(),
        text=True,
        capture_output=True,
        timeout=480,
        check=False,
    )

    combined_output = completed.stdout + completed.stderr
    fatal_matches = [pattern for pattern in FATAL_LOG_PATTERNS if pattern in combined_output]
    assert not fatal_matches, (
        f"{robot_name} PhysX PD tracking emitted fatal logs "
        f"{fatal_matches}\n"
        f"command: {' '.join(cmd)}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )

    assert completed.returncode == 0, (
        f"{robot_name} PhysX PD tracking test failed\n"
        f"command: {' '.join(cmd)}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )

    assert result_path.exists(), (
        f"{robot_name} PhysX PD tracking did not write result file "
        f"{result_path}\n"
        f"command: {' '.join(cmd)}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["robot"] == robot_name
    assert math.isfinite(result["joint_rms"])
    assert math.isfinite(result["joint_max"])


def _sinusoidal_command(robot_name, result_path, params):
    cmd = [
        sys.executable,
        str(ROOT / "tests" / "isaac_sinusoidal_tracking_runner.py"),
        "--robot",
        robot_name,
        "--base_mode",
        params["base_mode"],
        "--gains",
        "default",
        "--velocity_targets",
        "--duration_per_joint",
        params["duration_per_joint"],
        "--frequency",
        params["frequency"],
        "--amplitude_fraction",
        params["amplitude_fraction"],
        "--warmup_time",
        params["warmup_time"],
        "--max_joint_tracking_rms",
        params["max_joint_tracking_rms"],
        "--max_joint_tracking_max",
        params["max_joint_tracking_max"],
        "--result_path",
        str(result_path),
    ]
    # A robot that runs gravity-ON applies an analytical gravity feedforward so
    # the joints don't sag under uncompensated gravity.
    if params.get("gravity_comp"):
        cmd.append("--gravity_comp")
    return cmd


@pytest.mark.parametrize(("robot_name", "param_overrides"), SINUSOIDAL_TRACKING_CASES)
def test_physx_pd_tracks_sinusoidal_per_joint(robot_name, param_overrides, tmp_path):
    """Per-joint sinusoidal PD tracking: drive one joint at a time with a slow
    sinusoid (others held at default) and assert PhysX tracks it within RMS/max
    bounds. Complements the random-step-target test with a continuous-motion
    sweep that isolates each joint's drive gains."""
    result_path = tmp_path / f"{robot_name}_sinusoidal_tracking.json"
    params = {**SINUSOIDAL_TRACKING_DEFAULTS, **param_overrides}
    cmd = _sinusoidal_command(robot_name, result_path, params)
    completed = subprocess.run(
        cmd,
        cwd=ROOT,
        env=_env(),
        text=True,
        capture_output=True,
        timeout=900,
        check=False,
    )

    combined_output = completed.stdout + completed.stderr
    fatal_matches = [pattern for pattern in FATAL_LOG_PATTERNS if pattern in combined_output]
    assert not fatal_matches, (
        f"{robot_name} sinusoidal PD tracking emitted fatal logs "
        f"{fatal_matches}\n"
        f"command: {' '.join(cmd)}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )

    assert completed.returncode == 0, (
        f"{robot_name} sinusoidal PD tracking test failed\n"
        f"command: {' '.join(cmd)}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )

    assert "[sinusoidal] PASS" in combined_output, (
        f"{robot_name} sinusoidal PD tracking did not report the PASS marker\n"
        f"command: {' '.join(cmd)}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )

    assert result_path.exists(), (
        f"{robot_name} sinusoidal PD tracking did not write result file "
        f"{result_path}\n"
        f"command: {' '.join(cmd)}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["robot"] == robot_name
    assert result["num_tested_joints"] > 0, (
        f"{robot_name}: no joints were tested (no usable finite limits?)"
    )
    assert result["failures"] == [], (
        f"{robot_name} sinusoidal per-joint tracking failures: {result['failures']}"
    )
    for joint_result in result["results"]:
        assert math.isfinite(joint_result["rms"])
        assert math.isfinite(joint_result["max"])


@pytest.mark.parametrize("robot_name", FIXED_BASE_RESET_CASES)
def test_fixed_base_stays_put_across_elevated_resets(robot_name, tmp_path):
    """Three resets at a 0.5 m base height leave the root within 1 mm of where it spawned."""
    result_path = tmp_path / f"{robot_name}_fixed_base_resets.json"
    cmd = _fixed_base_reset_command(robot_name, result_path)
    completed = subprocess.run(
        cmd,
        cwd=ROOT,
        env=_env(),
        text=True,
        capture_output=True,
        timeout=480,
        check=False,
    )
    report = f"command: {' '.join(cmd)}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    combined_output = completed.stdout + completed.stderr
    fatal_matches = [pattern for pattern in FATAL_LOG_PATTERNS if pattern in combined_output]
    assert not fatal_matches, f"{robot_name} fixed-base resets emitted {fatal_matches}\n{report}"
    assert completed.returncode == 0, f"{robot_name} fixed-base resets failed\n{report}"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["root_drift"] is not None and result["root_drift"] <= 0.001, report
