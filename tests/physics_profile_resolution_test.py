"""The PhysX tracking tools load each robot config's own physics profile, also where two robots
share a USD dir (droid and droid_fr3)."""

from pathlib import Path

import pytest
import yaml

from fabrics_sim.utils.path_utils import get_robot_config_path, get_robot_physics_profile_path

ROOT = Path(__file__).resolve().parents[1]
ROBOT_CONFIGS = sorted(
    path.stem for path in (ROOT / "src/fabrics_sim/robot_configs").glob("*.yaml")
)


def _resolve(robot: str, prefer_high_pd: bool = False) -> tuple[str, str]:
    """Resolve as the tools' mains do, from the robot config's names."""
    with open(get_robot_config_path(f"{robot}.yaml"), encoding="utf-8") as f:
        config = yaml.safe_load(f)["robot"]
    return get_robot_physics_profile_path(
        config["asset_tree"],
        config.get("viz_robot_dir_name", config["robot_dir_name"]),
        config["robot_name"],
        config.get("viz_robot_name", config["robot_name"]),
        prefer_high_pd=prefer_high_pd,
    )


@pytest.mark.parametrize(
    ("robot", "profile"),
    [("droid", "droid_physics"), ("droid_fr3", "droid_fr3_physics")],
)
def test_droid_and_droid_fr3_load_their_own_profile(robot: str, profile: str) -> None:
    path, name = _resolve(robot)
    assert (name, Path(path).name) == (profile, f"{profile}.usd")


@pytest.mark.parametrize("robot", ROBOT_CONFIGS)
def test_every_robot_config_loads_an_existing_physics_profile(robot: str) -> None:
    path, name = _resolve(robot)
    assert name.endswith("_physics") and Path(path).exists(), (robot, path)


def test_high_pd_gains_load_the_high_pd_profile_where_one_exists() -> None:
    assert _resolve("franka", prefer_high_pd=True)[1] == "franka_physics_high_pd"
    assert _resolve("droid", prefer_high_pd=True)[1] == "droid_physics"


def test_a_robot_without_a_physics_profile_falls_back_to_the_named_asset() -> None:
    path, name = get_robot_physics_profile_path(
        "droid", "droid_sim", "nothing_fabric", "droid_robotiq"
    )
    assert (name, Path(path).name) == ("droid_robotiq", "droid_robotiq.usd")


def test_a_usd_name_without_the_fabric_suffix_is_rejected() -> None:
    with pytest.raises(ValueError, match="_fabric"):
        get_robot_physics_profile_path("droid", "droid_sim", "droid_robotiq", "droid_robotiq")
