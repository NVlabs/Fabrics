"""Every Droid profile shows the stock Franka arm visuals and a black Robotiq gripper."""

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdShade

from fabrics_sim.utils.path_utils import get_robot_usd_path
from fabrics_sim.utils.robot_trees import robot_tree_root
from scripts import build_droid_appearance_delta as appearance

PROFILES = (
    "droid_physics",
    "droid_rl",
    "droid_full",
    "droid_fabric",
    "droid_fr3_physics",
    "droid_fr3_rl",
    "droid_fr3_full",
    "droid_fr3_fabric",
    "droid_fr3_spawn",
)
GRAFT = f"/{appearance.GRAFT_PRIM_NAME}/"


def _prims(stage: Usd.Stage, predicate) -> list[Usd.Prim]:
    """The prims matching predicate, instance proxies included."""
    return [
        prim
        for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies())
        if predicate(prim)
    ]


def _bound(prim: Usd.Prim) -> Sdf.Path | None:
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    return material.GetPath() if material else None


@pytest.mark.parametrize("profile", PROFILES)
def test_droid_profile_grafts_the_stock_arm_visuals(profile: str) -> None:
    stage = Usd.Stage.Open(get_robot_usd_path("droid", "droid_sim", profile))
    meshes = _prims(stage, lambda prim: prim.IsA(UsdGeom.Mesh))
    assert meshes, profile
    grafted_links = set()
    for mesh in meshes:
        path = str(mesh.GetPath())
        visible = UsdGeom.Imageable(mesh).ComputeVisibility() != UsdGeom.Tokens.invisible
        if GRAFT in path:
            # The stock link geometry, its subsets bound to the asset's own materials.
            grafted_links.add(path.split(GRAFT)[0].rsplit("/", 1)[1])
            subsets = _prims(stage, lambda p, m=mesh: p.GetParent() == m)
            assert visible and subsets and all(_bound(s) for s in subsets), path
        elif f"/{appearance.GRIPPER_ROOT_LINK}/" in path:
            assert visible and _bound(mesh) == Sdf.Path(appearance.GRIPPER_MATERIAL), path
        elif any(f"/{link}/{link}" in path for link in appearance.GRAFTED_LINKS):
            # The link's own STL instances: the visual one gives way to the graft and the
            # collision one is a guide, which the renderer never draws.
            is_guide = UsdGeom.Imageable(mesh).ComputePurpose() == UsdGeom.Tokens.guide
            assert is_guide or not visible, path
        else:
            assert _bound(mesh) == Sdf.Path(appearance.ARM_MATERIAL), path
    assert grafted_links == set(appearance.GRAFTED_LINKS), profile


def test_droid_appearance_delta_is_the_generated_one() -> None:
    usd_dir = robot_tree_root("droid") / "USD" / "droid_sim"
    base_stage = Usd.Stage.Open(str(usd_dir / appearance.BASE_NAME))
    fresh = Sdf.Layer.CreateAnonymous(".usda")
    appearance.build(base_stage, fresh)
    committed = Sdf.Layer.FindOrOpen(str(usd_dir / appearance.DELTA_NAME))
    assert committed is not None, appearance.DELTA_NAME
    # The anonymous layer's identifier differs, so compare the authored content.
    assert committed.ExportToString() == fresh.ExportToString(), (
        "droid_appearance_delta.usda is stale: run scripts/build_droid_appearance_delta.py"
    )
