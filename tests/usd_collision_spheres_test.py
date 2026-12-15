"""USD collision sets preserve the deployed sphere geometry and ordering."""

import hashlib
import json
from pathlib import Path

import pytest
import yaml
from pxr import Sdf, Usd

from fabrics_sim.utils.robot_trees import robot_tree_root
from fabrics_sim.utils.usd_collision_spheres import read_collision_spheres

ROOT = Path(__file__).parents[1] / "src/fabrics_sim"
CONFIGS = sorted((ROOT / "robot_configs").glob("*.yaml"))
# Ordered frame/radius pairs from the deployed YAMLs, before migrating their source.
BASELINES = {
    "droid": "b0fe8bc98442c51299cd061e59c9537d52856bf74ef51179fec44551551a0bd0",
    # Pins the generated collision_spheres/droid_fr3.usda.
    "droid_fr3": "bc9091fa47a82fc5d76a98d7c11f83f30a9d0e893975b272401536b77aee7b36",
    "franka": "f715a234be25b19a74c273e29a0aa2c92d6ed881f379c6578cb563889c9fc262",
    "kuka_allegro": "99fa553437404dd3a7f557c6358086e8cc4dbd39b400db7cf926210dce281ee1",
    "rizon4s_sharpa": "ce52ea44b6996cb6fcc5dc31b6487701d235908816a4b9c25b15b314f2dbf0df",
}


@pytest.mark.parametrize("config", CONFIGS, ids=lambda path: path.stem)
def test_composed_collision_spheres_match_authoring_source(config: Path) -> None:
    cfg = yaml.safe_load(config.read_text())["robot"]
    layer = Sdf.Layer.FindOrOpen(
        str(
            robot_tree_root(cfg["asset_tree"])
            / "USD"
            / cfg["robot_dir_name"]
            / (cfg["robot_name"] + ".usd")
        )
    )
    session = Sdf.Layer.CreateAnonymous()
    stage = Usd.Stage.Open(layer, session)
    stage.SetEditTarget(session)
    for name, selection in cfg.get("usd_variants", {}).items():
        stage.GetDefaultPrim().GetVariantSet(name).SetVariantSelection(selection)
    expected = read_collision_spheres(
        Usd.Stage.Open(
            str(robot_tree_root(cfg["asset_tree"]) / "collision_spheres" / (config.stem + ".usda"))
        )
    )
    assert list(read_collision_spheres(stage).items()) == list(expected.items())
    assert (
        hashlib.sha256(json.dumps(list(expected.items())).encode()).hexdigest()
        == BASELINES[config.stem]
    )
    stage.GetDefaultPrim().GetVariantSet("collisionSpheres").SetVariantSelection("hidden")
    assert list(read_collision_spheres(stage).items()) == list(expected.items())


def test_missing_collision_set_is_rejected() -> None:
    with pytest.raises(ValueError, match="collisionSpheres"):
        read_collision_spheres(Usd.Stage.CreateInMemory())


@pytest.mark.parametrize("key", ["collision_sphere_frames", "collision_sphere_radii"])
def test_yaml_sphere_overrides_are_rejected(key: str) -> None:
    from fabrics_sim.fabrics.global_fabric import GlobalFabric

    with pytest.raises(ValueError, match="authored in USD"):
        GlobalFabric(
            "kuka_allegro.yaml",
            1,
            "cpu",
            1.0 / 60,
            fabric_param_overrides={"body_repulsion": {key: []}},
        )
