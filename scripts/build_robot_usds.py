#!/usr/bin/env python3
"""Regenerate shared USD layers, optionally importing the bases first.

Base recipes live in scripts/robot_autogen.yaml. The default delta/profile
chain needs USD Python bindings; --base also needs Isaac Sim.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

from fabrics_sim.utils.path_utils import writable_models_directory

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RECIPES = SCRIPTS / "robot_autogen.yaml"
DELTA_CHAIN = (
    # Before the plant and fabrics deltas, which read the FR3 URDFs it derives from the stock ones.
    "build_droid_fr3_urdfs.py",
    # Before the plant delta, the physics delta and the profiles, which compose the appearance
    # delta it authors against the current Droid base.
    "build_droid_appearance_delta.py",
    "build_droid_fr3_plant_delta.py",
    "build_physics_delta.py",
    "build_fabrics_delta.py",
    "build_rl_delta.py",
    "build_profiles.py",
    "build_robot_changelogs.py",
)


def run_base(isaac_python: str, pxr_python: str, models_dir: Path) -> None:
    """Import the configured bases, then restore the Rizon artist materials."""
    with RECIPES.open(encoding="utf-8") as stream:
        recipes = yaml.safe_load(stream)
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES")
    conda_bins = {
        (Path(value) / "bin").resolve()
        for key, value in env.items()
        if value and (key == "CONDA_PREFIX" or key.startswith("CONDA_PREFIX_"))
    }
    for key in ("CONDA_EXE", "CONDA_PYTHON_EXE"):
        if env.get(key):
            conda_bins.add(Path(env[key]).resolve().parent)
    for key in list(env):
        if key.startswith("CONDA_"):
            del env[key]
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    # Use this checkout's path validator without inheriting the caller's Python environment.
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PATH"] = os.pathsep.join(
        path for path in env["PATH"].split(os.pathsep) if Path(path).resolve() not in conda_bins
    )
    for robot, recipe in recipes.items():
        if "prepare_script" in recipe:
            subprocess.run(
                [
                    pxr_python,
                    str(SCRIPTS / recipe["prepare_script"]),
                    "--models-dir",
                    str(models_dir),
                ],
                cwd=ROOT,
                check=True,
            )
        subprocess.run(
            [
                isaac_python,
                str(SCRIPTS / "urdf_to_usd.py"),
                "--robot",
                robot,
                "--models-dir",
                str(models_dir),
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            pxr_python,
            str(SCRIPTS / "fix_rizon4s_sharpa_materials.py"),
            "--models-dir",
            str(models_dir),
        ],
        check=True,
    )


def run_deltas(pxr_python: str, models_dir: Path) -> None:
    """Build layers in dependency order; failed generators abort the chain."""
    for script in DELTA_CHAIN:
        subprocess.run(
            [pxr_python, str(SCRIPTS / script), "--models-dir", str(models_dir)], check=True
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", action="store_true", help="also regenerate imported base USDs")
    parser.add_argument("--isaac-python", help="Isaac Sim interpreter or python.sh for --base")
    parser.add_argument("--python", default=sys.executable, help="interpreter with USD bindings")
    parser.add_argument("--models-dir", type=writable_models_directory, required=True)
    args = parser.parse_args()
    if args.base:
        if not args.isaac_python:
            parser.error("--base requires --isaac-python")
        run_base(args.isaac_python, args.python, args.models_dir)
    run_deltas(args.python, args.models_dir)


if __name__ == "__main__":
    main()
