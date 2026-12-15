"""Source distributions retain runtime data without a Git file finder."""

import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path


def test_wheel_from_sdist_contains_runtime_data(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "source"
    source.mkdir()
    for name in ("setup.py", "setup.cfg", "pyproject.toml", "MANIFEST.in", "README.md"):
        shutil.copy2(root / name, source / name)
    shutil.copytree(
        root / "src", source / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info")
    )
    expected = {
        path.relative_to(root / "src").as_posix(): path.read_bytes()
        for path in (root / "src/fabrics_sim").rglob("*")
        if path.suffix in {".yaml", ".urdf"}
    }
    assert "fabrics_sim/robot_configs/franka.yaml" in expected
    assert "fabrics_sim/models/robot_trees.yaml" in expected

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from setuptools.build_meta import build_sdist; build_sdist('dist')",
        ],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
    )
    with tarfile.open(next((source / "dist").glob("*.tar.gz"))) as archive:
        archive.extractall(tmp_path / "unpacked", filter="data")
    unpacked = next((tmp_path / "unpacked").iterdir())
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from setuptools.build_meta import build_wheel; build_wheel('dist')",
        ],
        cwd=unpacked,
        check=True,
        capture_output=True,
        text=True,
    )
    with zipfile.ZipFile(next((unpacked / "dist").glob("*.whl"))) as wheel:
        actual = {
            name: wheel.read(name)
            for name in wheel.namelist()
            if Path(name).suffix in {".yaml", ".urdf"}
        }
    assert actual == expected
