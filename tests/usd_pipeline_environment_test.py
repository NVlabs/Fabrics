"""Isaac imports isolate the active Conda environment without hiding unrelated tools."""

import os
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from scripts import build_robot_usds


def test_base_import_removes_conda_bins_but_preserves_unrelated_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipes = tmp_path / "recipes.yaml"
    recipes.write_text(yaml.safe_dump({"probe": {}}))
    monkeypatch.setattr(build_robot_usds, "RECIPES", recipes)
    monkeypatch.setenv("CONDA_PREFIX", "/opt/miniforge/envs/isaac")
    monkeypatch.setenv("CONDA_PREFIX_1", "/opt/miniforge")
    monkeypatch.setenv("CONDA_PYTHON_EXE", "/opt/miniforge/bin/python")
    monkeypatch.setenv("CONDA_EXE", "/opt/miniforge/bin/conda")
    monkeypatch.setenv("PYTHONPATH", "/opt/miniforge/envs/isaac/lib")
    monkeypatch.setenv("PYTHONHOME", "/opt/miniforge/envs/isaac")
    monkeypatch.setenv(
        "PATH",
        os.pathsep.join(
            [
                "/opt/miniforge/envs/isaac/bin",
                "/opt/miniforge/bin",
                "/srv/conda-controller/bin",
                "/usr/bin",
            ]
        ),
    )
    run = Mock()
    monkeypatch.setattr(build_robot_usds.subprocess, "run", run)
    build_robot_usds.run_base("/isaac/python.sh", "/tools/python", tmp_path)
    imported = run.call_args_list[0]
    assert imported.args[0][0] == "/isaac/python.sh"
    environment = imported.kwargs["env"]
    assert environment["PATH"].split(os.pathsep) == ["/srv/conda-controller/bin", "/usr/bin"]
    assert not any(key.startswith("CONDA_") for key in environment)
    assert environment["PYTHONPATH"] == str(build_robot_usds.ROOT / "src")
    assert "PYTHONHOME" not in environment
    assert environment["OMNI_KIT_ACCEPT_EULA"] == "YES"
    assert os.environ["CONDA_PREFIX"] == "/opt/miniforge/envs/isaac"


def test_base_fixture_default_command_covers_exactly_the_packaged_recipes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import fix_base_fixture_variant

    recipes = yaml.safe_load(build_robot_usds.RECIPES.read_text())
    for recipe in recipes.values():
        path = tmp_path / recipe["usd"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr("sys.argv", ["fix_base_fixture_variant.py", "--models-dir", str(tmp_path)])
    migrated = []

    def migrate(path: Path, selection: str, fixed_root_mode: str) -> None:
        assert path.is_file(), f"Default migration selected a missing asset: {path}"
        migrated.append((path, selection, fixed_root_mode))

    monkeypatch.setattr(fix_base_fixture_variant, "migrate", migrate)
    fix_base_fixture_variant.main()
    expected = [
        (
            tmp_path / recipe["usd"],
            "fixed" if recipe.get("fixed_base", True) else "floating",
            recipe["fixed_root_mode"],
        )
        for recipe in recipes.values()
    ]
    assert migrated == expected
