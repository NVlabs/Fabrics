"""Regenerate the Rizon4s-Sharpa robot USD from the urdf, end to end.

The urdf is the single source of truth for structure, mass properties, and
collision; the vision USDA contributes what urdf cannot express (UV-mapped
artist meshes, PBR materials, textures). The pipeline:

  1. convert urdf -> USD with Isaac Sim's importer (fixed joints NOT merged:
     the importer's merge has dropped geometry and mis-composed inertia),
     restating mass properties and drive gains from the urdf, which the
     importer mangles,
  2. graft artist meshes/materials/textures (fix_rizon4s_sharpa_materials.py),
  3. flatten rigid bodies onto the robot root (flatten_usd_bodies.py
     — the importer nests them along the kinematic chain, which breaks the
     <robot_prim>/<body> paths consumers address bodies by),
  4. verify completeness and fidelity against the urdf (fail loud),
  5. write and verify an alternate single-file asset whose rendered geometry
     uses native USD instances; rigid bodies, joints, collision geometry, and
     the body prims addressed by sensors remain unique,
  6. write and verify a compact instanceable variant with repeated corner
     normals/UVs shared at vertices, preserving hard edges and texture seams.

The output is a reproducible artifact of (urdf, vision donor layer, importer
version). Visually inspect regenerated USDs in Isaac Sim before committing.

Run with:
    OMNI_KIT_ACCEPT_EULA=YES python scripts/generate_rizon4s_sharpa_usd.py

The display asset the fabric visualizer loads goes through the same convert,
graft, flatten and verify stages (no instanceable variant):
    OMNI_KIT_ACCEPT_EULA=YES python scripts/generate_rizon4s_sharpa_usd.py --display-asset
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from fabrics_sim.utils.path_utils import writable_models_directory

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
FABRICS_SIM_ROOT = os.path.dirname(SCRIPTS_DIR)


def run_stage(name: str, argv: list[str]) -> None:
    print(f"\n=== {name} ===", flush=True)
    subprocess.run([sys.executable] + argv, check=True, cwd=FABRICS_SIM_ROOT)


def build_baseline(output_usd: str, total_stages: int, models_dir: Path) -> None:
    """Convert, graft, flatten and verify one asset from the urdf."""
    urdf = str(models_dir / "urdf/rizon4s_sharpa/rizon4s_sharpa_no_spheres.urdf")
    run_stage(
        f"1/{total_stages} convert urdf -> USD (unmerged)",
        [
            os.path.join(SCRIPTS_DIR, "urdf_to_usd.py"),
            "--models-dir",
            str(models_dir),
            "--urdf",
            urdf,
            "--usd",
            output_usd,
        ],
    )
    if not os.path.exists(output_usd):
        raise RuntimeError(f"converter reported success but wrote no {output_usd}")
    run_stage(
        f"2/{total_stages} graft artist meshes/materials/textures",
        [
            os.path.join(SCRIPTS_DIR, "fix_rizon4s_sharpa_materials.py"),
            "--models-dir",
            str(models_dir),
            "--usd",
            output_usd,
        ],
    )
    run_stage(
        f"3/{total_stages} flatten rigid bodies onto the robot root",
        [os.path.join(SCRIPTS_DIR, "flatten_usd_bodies.py"), "--usd", output_usd],
    )
    run_stage(
        f"4/{total_stages} verify baseline against urdf",
        [
            os.path.join(SCRIPTS_DIR, "verify_usd_against_urdf.py"),
            "--usd",
            output_usd,
            "--urdf",
            urdf,
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--display-asset",
        action="store_true",
        help="Regenerate the visualizer's display asset instead of the training asset.",
    )
    parser.add_argument("--models-dir", type=writable_models_directory, required=True)
    args = parser.parse_args()
    models_dir = args.models_dir
    robot_dir = models_dir / "urdf/rizon4s_sharpa"
    urdf = str(robot_dir / "rizon4s_sharpa_no_spheres.urdf")
    vision_dir = robot_dir / "rizon4s_sharpa_no_spheres"
    output_usd = str(vision_dir / "rizon4s_sharpa_no_spheres_generated.usd")
    instanceable_output_usd = str(
        vision_dir / "rizon4s_sharpa_no_spheres_visual_instanceable_generated.usd"
    )
    compact_output_usd = str(
        vision_dir / "rizon4s_sharpa_no_spheres_visual_instanceable_compact_generated.usd"
    )
    display_usd = str(models_dir / "USD/rizon4s_sharpa/rizon4s_sharpa.usd")
    env_note = os.environ.get("OMNI_KIT_ACCEPT_EULA")
    if env_note != "YES":
        os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    if args.display_asset:
        build_baseline(display_usd, total_stages=4, models_dir=models_dir)
        print(f"\nDisplay asset complete: {display_usd}")
        print("Visually inspect in Isaac Sim before committing.")
        return
    build_baseline(output_usd, total_stages=8, models_dir=models_dir)
    run_stage(
        "5/8 create single-file instanceable visual asset",
        [
            os.path.join(SCRIPTS_DIR, "make_rizon4s_sharpa_visuals_instanceable.py"),
            "--input",
            output_usd,
            "--output",
            instanceable_output_usd,
        ],
    )
    run_stage(
        "6/8 verify instanceable asset against urdf",
        [
            os.path.join(SCRIPTS_DIR, "verify_usd_against_urdf.py"),
            "--usd",
            instanceable_output_usd,
            "--urdf",
            urdf,
        ],
    )
    run_stage(
        "7/8 compact instanceable visual attributes",
        [
            os.path.join(SCRIPTS_DIR, "compact_rizon4s_sharpa_visuals.py"),
            "--input",
            instanceable_output_usd,
            "--output",
            compact_output_usd,
        ],
    )
    run_stage(
        "8/8 verify compact asset against urdf",
        [
            os.path.join(SCRIPTS_DIR, "verify_usd_against_urdf.py"),
            "--usd",
            compact_output_usd,
            "--urdf",
            urdf,
        ],
    )
    print(f"\nPipeline complete: {output_usd}")
    print(f"Instanceable visual asset: {instanceable_output_usd}")
    print(f"Compact instanceable visual asset: {compact_output_usd}")
    print("Visually inspect in Isaac Sim before committing.")


if __name__ == "__main__":
    main()
