"""setup.py declares per-platform requirements through environment markers."""

import runpy
from pathlib import Path

import pytest
import setuptools
from packaging.requirements import Requirement

SETUP_PY = Path(__file__).resolve().parents[1] / "setup.py"


def _install_requires(monkeypatch: pytest.MonkeyPatch) -> list[Requirement]:
    captured = {}
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: captured.update(kwargs))
    runpy.run_path(str(SETUP_PY))
    return [Requirement(line) for line in captured["install_requires"]]


def _resolved(requirements: list[Requirement], machine: str, python: str) -> dict[str, str]:
    env = {"platform_machine": machine, "python_version": python, "sys_platform": "linux"}
    return {
        req.name: str(req.specifier)
        for req in requirements
        if req.marker is None or req.marker.evaluate(env)
    }


@pytest.mark.parametrize("python", ["3.10", "3.11", "3.12"])
def test_x86_64_requires_torch_and_usd_core(monkeypatch: pytest.MonkeyPatch, python: str) -> None:
    resolved = _resolved(_install_requires(monkeypatch), "x86_64", python)
    assert resolved == {
        "torch": ">=2.4.0",
        "warp-lang": ">=1.10.0",
        "newton": ">=1.1",
        "usd-core": ">=25.5",
        "pyyaml": "",
        "trimesh": "",
        "scipy": "",
        "numpy": ">=1.23.5",
        "huggingface_hub": ">=1.22",
        "hf_xet": ">=1.6",
    }


@pytest.mark.parametrize("python,has_usd_core", [("3.10", False), ("3.11", True), ("3.12", True)])
def test_aarch64_skips_torch_and_usd_core_without_a_wheel(
    monkeypatch: pytest.MonkeyPatch, python: str, has_usd_core: bool
) -> None:
    resolved = _resolved(_install_requires(monkeypatch), "aarch64", python)
    assert "torch" not in resolved
    assert ("usd-core" in resolved) is has_usd_core
    assert {"warp-lang", "newton", "pyyaml", "trimesh", "scipy", "numpy"} <= resolved.keys()
