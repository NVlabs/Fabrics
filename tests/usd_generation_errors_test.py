"""A failed asset build must not report success with an older delta on disk."""

from pathlib import Path

import pytest

from fabrics_sim.utils.robot_trees import robot_tree_root
from scripts import build_physics_delta, build_rl_delta


def test_physics_build_rejects_missing_gains() -> None:
    spec = {**build_physics_delta.SPECS["franka"], "gains": {}}
    with pytest.raises(ValueError, match="gains"):
        build_physics_delta.build_robot("franka", spec, robot_tree_root("franka"))


@pytest.mark.parametrize("init", ({}, None))
def test_rl_build_rejects_missing_home_without_replacing_existing_delta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, init: dict | None
) -> None:
    (tmp_path / "USD").mkdir()
    delta = tmp_path / "USD/robot_rl_delta.usda"
    delta.write_text("previous artifact")
    with pytest.raises(ValueError, match="init_pos"):
        build_rl_delta.build_robot("robot", {"init_pos": init, "out_dir": "."}, tmp_path)
    assert delta.read_text() == "previous artifact"
