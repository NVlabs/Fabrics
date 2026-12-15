"""Runtime variant preflight uses the same strict contract as kinematics."""

from pathlib import Path

import pytest
from pxr import Usd, UsdGeom

from fabrics_sim.visualization.isaaclab_robot_runtime import (
    articulation_joint_indices,
    runtime_variant_selections,
)


@pytest.fixture
def asset(tmp_path: Path) -> Path:
    path = tmp_path / "robot.usda"
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/robot").GetPrim()
    stage.SetDefaultPrim(root)
    for name, choices in {
        "baseFixture": ("fixed", "floating"),
        "Physics": ("physx", "none"),
        "handConfiguration": ("full", "no_hands"),
    }.items():
        variant = root.GetVariantSets().AddVariantSet(name)
        for choice in choices:
            variant.AddVariant(choice)
        variant.SetVariantSelection(choices[0])
    stage.GetRootLayer().Save()
    return path


def test_optional_sphere_default_does_not_invent_variant_sets(asset: Path) -> None:
    before = asset.read_bytes()
    selections = runtime_variant_selections(str(asset), "fixed", {"handConfiguration": "no_hands"})
    assert selections == {
        "handConfiguration": "no_hands",
        "baseFixture": "fixed",
        "Physics": "physx",
    }
    assert asset.read_bytes() == before
    stage = Usd.Stage.Open(str(asset))
    assert stage.GetDefaultPrim().GetVariantSet("handConfiguration").GetVariantSelection() == "full"


@pytest.mark.parametrize(
    "selections,match",
    [
        ({"collisionSpheres": "hidden"}, "has no variant set"),
        ({"handConfiguration": "typo"}, "has no handConfiguration variant"),
        ({"baseFixture": "floating"}, "conflicts with runtime"),
        ({"Physics": "none"}, "conflicts with runtime"),
    ],
)
def test_runtime_rejects_unknown_or_conflicting_choices(
    asset: Path, selections: dict[str, str], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        runtime_variant_selections(str(asset), "fixed", selections)


def test_sphere_visibility_default_and_explicit_override(asset: Path) -> None:
    stage = Usd.Stage.Open(str(asset))
    variants = stage.GetDefaultPrim().GetVariantSets().AddVariantSet("collisionSpheres")
    for choice in ("hidden", "visible"):
        variants.AddVariant(choice)
    variants.SetVariantSelection("visible")
    stage.GetRootLayer().Save()
    assert runtime_variant_selections(str(asset), "floating")["collisionSpheres"] == "hidden"
    assert (
        runtime_variant_selections(str(asset), "fixed", {"collisionSpheres": "visible"})[
            "collisionSpheres"
        ]
        == "visible"
    )
    assert variants.GetVariantSelection() == "visible"


@pytest.mark.parametrize("actual", (["arm"], ["arm", "hand", "unexpected"]))
def test_structural_variants_require_matching_controller_joints(actual: list[str]) -> None:
    with pytest.raises(ValueError, match="select matching USD variants"):
        articulation_joint_indices(["arm", "hand"], actual, [])


def test_joint_mapping_allows_only_declared_virtual_base_dofs() -> None:
    assert articulation_joint_indices(
        ["base_x", "base_y", "base_yaw", "arm", "hand"],
        ["hand", "arm"],
        ["base_x", "base_y", "base_yaw"],
    ) == [4, 3]


def test_joint_mapping_rejects_partial_mobile_base() -> None:
    with pytest.raises(ValueError, match="all be modeled or all be virtual"):
        articulation_joint_indices(
            ["base_x", "base_y", "base_yaw", "arm"],
            ["base_x", "arm"],
            ["base_x", "base_y", "base_yaw"],
        )
