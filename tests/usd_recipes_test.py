"""Conversion recipes and packaged bases share the profile root contract."""

from pathlib import Path

import pytest
import yaml
from pxr import Usd, UsdPhysics

from fabrics_sim.utils.robot_trees import robot_tree_root

RECIPES = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "scripts/robot_autogen.yaml").read_text()
)


@pytest.mark.parametrize("robot", RECIPES)
def test_recipe_inputs_and_imported_physics_root(robot: str) -> None:
    recipe = RECIPES[robot]
    assert (robot_tree_root(robot) / recipe["urdf"]).is_file()
    stage = Usd.Stage.Open(str(robot_tree_root(robot) / recipe["usd"]))
    root = stage.GetDefaultPrim()
    assert root.GetName() == robot
    assert root.GetVariantSet("Physics").GetVariantSelection() == "physx"
    assert set(root.GetVariantSet("baseFixture").GetVariantNames()) == {"fixed", "floating"}
    assert any(prim.HasAPI(UsdPhysics.RigidBodyAPI) for prim in stage.Traverse())
    assert sum(prim.HasAPI(UsdPhysics.ArticulationRootAPI) for prim in stage.Traverse()) == 1
