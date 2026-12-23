# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.
"""Unit tests for `initialize_warp`'s kernel cache location.

Each case runs in a fresh interpreter with the cache location of Warp's own
resolution under the test's temporary directory, so no case reads or writes a
real cache and Warp's initialisation state does not leak between cases.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
SRC = TESTS.parent / "src"
CHILD = TESTS / "initialize_warp_child.py"


def run_python(args: list[str], env: dict[str, str]) -> str:
    """Runs a fresh interpreter and returns the last line it prints."""
    result = subprocess.run(
        [sys.executable, *args], env=env, check=True, capture_output=True, text=True
    )
    return result.stdout.splitlines()[-1]


@pytest.mark.parametrize("order", ["warp_first", "fabrics_first"])
@pytest.mark.parametrize("variable", ["WARP_CACHE_PATH", "XDG_CACHE_HOME"])
def test_initialize_warp_nests_its_cache_under_warps_resolved_cache(
    tmp_path: Path, order: str, variable: str
) -> None:
    """Both names land under Warp's own cache root, whichever initialises Warp first."""
    location = tmp_path / "location"
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in ("WARP_CACHE_PATH", "XDG_CACHE_HOME")
    }
    env[variable] = str(location)
    env["CUDA_VISIBLE_DEVICES"] = ""

    # The root Warp alone resolves under the same environment, so the layout below
    # it stays Warp's to define.
    root = Path(
        run_python(
            [
                "-c",
                "import warp; warp.config.log_level = warp.LOG_WARNING; warp.init();"
                " print(warp.config.kernel_cache_dir)",
            ],
            env,
        )
    )
    assert root.resolve().is_relative_to(location.resolve()), root

    resolved = json.loads(run_python([str(CHILD), order, str(SRC)], env))

    assert resolved["first"] == str(root / "warpcache_0")
    assert resolved["first_exists"]
    assert resolved["second"] == str(root / "warpcache_fabric_steps_test")
    assert resolved["value"] == 1.0
    modules = [entry.name for entry in (root / "warpcache_fabric_steps_test").iterdir()]
    assert any(name.startswith("wp___main__") for name in modules), modules
