"""Generated sphere configs resolve meshes from an explicit writable tree."""

import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.generate_collision_spheres import generate_init_config, main, resolve_mesh_path


def test_init_rejects_a_urdf_outside_the_models_directory(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    urdf = tmp_path / "robot.urdf"
    urdf.write_text('<robot name="robot"/>')
    config = tmp_path / "config.yaml"
    with pytest.raises(ValueError, match="URDF must be inside --models-dir") as error:
        generate_init_config(str(urdf), str(config), models)
    assert str(urdf) in str(error.value)
    assert str(models) in str(error.value)
    assert not config.exists()


def test_init_cli_reports_misplaced_urdf_without_traceback(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    urdf = tmp_path / "robot.urdf"
    urdf.write_text('<robot name="robot"/>')
    config = tmp_path / "config.yaml"
    script = Path(__file__).resolve().parents[1] / "scripts/generate_collision_spheres.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "init",
            "--urdf",
            str(urdf),
            "--output_config",
            str(config),
            "--models-dir",
            str(models),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "error: URDF must be inside --models-dir" in result.stderr
    assert str(urdf) in result.stderr
    assert str(models) in result.stderr
    assert "Traceback" not in result.stderr
    assert not config.exists()


def test_init_config_uses_models_relative_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = tmp_path / "models copy"
    robot = models / "urdf" / "robot"
    robot.mkdir(parents=True)
    mesh = robot / "link.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    urdf = robot / "robot.urdf"
    urdf.write_text(
        '<robot name="robot"><link name="arm_link"><collision><geometry>'
        '<mesh filename="link.obj"/></geometry></collision></link></robot>'
    )
    config_path = tmp_path / "sphere config.yaml"
    generate_init_config(str(urdf), str(config_path), models)
    config = yaml.safe_load(config_path.read_text())
    link = config["groups"][0]["links"][0]
    resolved = resolve_mesh_path(link["mesh"], models / config["mesh_dir"], models)
    assert Path(resolved) == mesh
    assert models / config["output_urdf"] == robot / "collision_spheres.urdf"
    assert models / config["source_urdf"] == urdf
    command = capsys.readouterr().out.split("3. Run: ", 1)[1].strip()
    assert shlex.split(command)[-3:] == [str(config_path), "--models-dir", str(models)]


@pytest.mark.parametrize("command", ["init", "generate"])
def test_models_dir_has_help(
    command: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["generate_collision_spheres.py", command, "--help"])
    with pytest.raises(SystemExit):
        main()
    usage = capsys.readouterr().out
    options = usage.split("options:", 1)[1]
    models_dir_help = options.split("--models-dir MODELS_DIR", 1)[1].split("\n  -", 1)[0]
    assert "model-tree root" in models_dir_help
