"""Kit shutdown must not turn an integration-check exception into success."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "error", ["FileNotFoundError('nonexistent_robot')", "TypeError('unsupported SDK')"]
)
def test_spawn_runner_preserves_failure_before_kit_shutdown(tmp_path: Path, error: str) -> None:
    runner = Path(__file__).with_name("isaac_robot_env_spawn_runner.py")
    module = ast.parse(runner.read_text())
    main = next(
        node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    # Run the real entrypoint in a subprocess with a shutdown that exits zero, like Kit.
    script = tmp_path / "probe.py"
    script.write_text(
        "import argparse, os, sys, traceback\n"
        "from types import SimpleNamespace\n"
        "_simulation_app = SimpleNamespace(close=lambda: os._exit(0))\n"
        "def add_fabrics_isaaclab_args(parser): pass\n"
        f"def _run_robot(*args): raise {error}\n" + ast.unparse(main) + "\nmain()\n"
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    assert "Traceback" in result.stderr


@pytest.mark.parametrize(
    "runner_name",
    [
        "test_bridge_isaacsim.py",
        "test_register_from_usd_isaacsim.py",
        "test_bridge_interactive_scene.py",
    ],
)
@pytest.mark.parametrize("fail", [True, False])
def test_bridge_entrypoint_preserves_status(tmp_path, runner_name, fail):
    module = ast.parse(Path(__file__).with_name(runner_name).read_text())
    entrypoint = next(
        node
        for node in module.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'"
    )
    script = tmp_path / "bridge_probe.py"
    main = "raise RuntimeError('injected failure')" if fail else "print('PASS', flush=True)"
    script.write_text(
        "import os, sys, traceback\nfrom types import SimpleNamespace\n"
        "_sim_app = SimpleNamespace(close=lambda: os._exit(0))\n"
        f"def main(): {main}\n" + ast.unparse(entrypoint)
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert result.returncode == int(fail), result.stderr
    assert ("Traceback" in result.stderr) == fail
    if not fail:
        assert "PASS" in result.stdout
