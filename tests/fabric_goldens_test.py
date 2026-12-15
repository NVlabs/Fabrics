import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.fabric_golden_utils import (
    assert_golden_close,
    load_goldens,
)


def _compute_robot_golden_in_subprocess(robot_name, output_path):
    return subprocess.run(
        [sys.executable, str(Path(__file__).parent / "goldens/generate_fabric_goldens.py"),
         "--robots", robot_name, "--output", str(output_path)],
        check=False,
        text=True,
        capture_output=True,
    )


def test_fabric_parser_and_behavior_goldens(tmp_path):
    try:
        expected = load_goldens()
    except FileNotFoundError:
        pytest.fail(
            "Missing fabric goldens. Regenerate with "
            "`python tests/goldens/generate_fabric_goldens.py`."
        )

    for robot_name in expected["robots"]:
        actual_path = tmp_path / f"{robot_name}.json"
        result = _compute_robot_golden_in_subprocess(robot_name, actual_path)
        output = result.stdout + result.stderr
        if "CUDA device requested but unavailable" in output:
            pytest.skip(output)
        assert result.returncode == 0, output

        actual = json.loads(actual_path.read_text())
        robot_expected = {
            "schema_version": expected["schema_version"],
            "robots": {robot_name: expected["robots"][robot_name]},
        }

        assert_golden_close(actual, robot_expected)
