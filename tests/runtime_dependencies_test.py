"""URDF authoring dependencies are opt-in on both supported host architectures."""

import os
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import setuptools


@pytest.mark.parametrize("architecture", ("x86_64", "aarch64"))
def test_urdfpy_is_an_asset_tools_extra(architecture: str, monkeypatch: pytest.MonkeyPatch) -> None:
    arguments = {}
    monkeypatch.setattr(os, "uname", lambda: SimpleNamespace(machine=architecture))
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: arguments.update(kwargs))
    runpy.run_path(str(Path(__file__).parents[1] / "setup.py"))
    assert "urdfpy" not in arguments["install_requires"]
    assert "trimesh" in arguments["install_requires"]
    assert "urdfpy" in arguments["extras_require"]["asset-tools"]
