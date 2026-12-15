"""Re-author the baseFixture variant on existing base USDs, in-place, without a
full Isaac re-import.

This reuses ``urdf_to_usd.author_base_fixture_variants`` so migrated assets are
identical to freshly converted ones:

  * `floating` -> ArticulationRootAPI on the base link, no world joint.
  * `fixed`    -> a world FixedJoint pins the base link. The pinned link keeps
                  ArticulationRootAPI; the world joint is only the pin.

The articulation root prim can differ between variants, so switch the variant
with the simulation STOPPED (the per-variant articulation is built fresh on the
next play).

The base USDs are single-layer with inline geometry, so we flatten the floating
selection (dropping any prior variant set cleanly) and re-author.
"""

import argparse
import sys
from pathlib import Path

import yaml
from pxr import Usd

from fabrics_sim.utils.path_utils import writable_models_directory

ROOT = Path(__file__).resolve().parents[1]

RECIPES = Path(__file__).with_name("robot_autogen.yaml")
sys.path.insert(0, str(ROOT / "scripts"))
from urdf_to_usd import author_base_fixture_variants, remove_physics_scene  # noqa: E402


def migrate(path: Path, default_sel: str, fixed_root_mode: str = "link") -> None:
    stage = Usd.Stage.Open(str(path))
    dp = stage.GetDefaultPrim()
    vs = dp.GetVariantSets().GetVariantSet("baseFixture")
    if vs:
        vs.SetVariantSelection("floating")  # expose the base-link root

    # Flatten with floating selected -> a clean free-floating stage (root on the
    # base link, no baseFixture variant set): the same shape a fresh import has.
    flat = stage.Flatten()
    fstage = Usd.Stage.Open(flat)
    # A prior (non-structural) migration baked an always-present world joint into
    # the base layer; flattening floating carries it over. Drop it so the
    # re-authored structural variant starts from a clean free-floating stage.
    jp = fstage.GetDefaultPrim().GetPath().AppendChild("base_fixture_world_joint")
    if fstage.GetPrimAtPath(jp):
        fstage.RemovePrim(jp)
    author_base_fixture_variants(
        fstage,
        default_fixed_base=(default_sel == "fixed"),
        fixed_root_mode=fixed_root_mode,
    )
    remove_physics_scene(fstage)  # asset carries no scene; the sim owns it
    # Z-up at meter scale (Isaac); guard against a flatten dropping it.
    flat.pseudoRoot.SetInfo("upAxis", "Z")
    flat.pseudoRoot.SetInfo("metersPerUnit", 1.0)
    flat.Export(str(path))
    print(f"  migrated {path} (default={default_sel}, fixed_root_mode={fixed_root_mode})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", type=writable_models_directory, required=True)
    ap.add_argument("assets", nargs="*", help="rel-paths under USD/ to migrate (default: all).")
    args = ap.parse_args()
    usd_dir = args.models_dir / "USD"
    recipes = yaml.safe_load(RECIPES.read_text())
    assets = {
        str(Path(recipe["usd"]).relative_to("USD")): (
            "fixed" if recipe.get("fixed_base", True) else "floating",
            recipe["fixed_root_mode"],
        )
        for recipe in recipes.values()
    }
    selected = args.assets or list(assets)
    # Validate the full request before rewriting any existing asset.
    for rel in selected:
        if rel not in assets:
            ap.error(f"unknown asset {rel}; known: {list(assets)}")
        if not (usd_dir / rel).is_file():
            raise FileNotFoundError(usd_dir / rel)
    for rel in selected:
        selection, root_mode = assets[rel]
        migrate(usd_dir / rel, selection, fixed_root_mode=root_mode)


if __name__ == "__main__":
    main()
