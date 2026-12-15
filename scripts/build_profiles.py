"""Compose per-robot profile USDs from the delta layers.

Profiles are thin root layers that sublayer a subset of deltas over the base
(strongest first, base last):

  <robot>_physics.usd = [physics, base]              (built by build_physics_delta)
  <robot>_fabric.usd  = [fabrics, physics, base]     (spheres + fabric home + gains)
  <robot>_rl.usd      = [rl, physics, base]          (cfg home + gains; the RL delta
                                                      will also carry RL-training-only
                                                      overrides, e.g. fingertip mass)
  <robot>_full.usd    = [rl, fabrics, physics, base] (RL home wins by precedence)

A robot's simulation-only delta (build_physics_delta SPECS "sim_delta", droid_fr3's
articulation-root placement) sits under the physics delta in the physics, RL and full
profiles, and the fabric profile leaves it out.
"""

import argparse
import sys
from pathlib import Path

from pxr import Sdf, Usd

from fabrics_sim.utils.path_utils import writable_models_directory

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "scripts"))
from build_physics_delta import SPECS as PHYS_SPECS  # noqa: E402

# robot -> (usd_subdir, base_usd_filename), from the physics spec so these profiles compose the
# base <robot>_physics.usd composes. Deltas are <robot>_{physics,fabrics,rl}_delta.usda.
SINGLE_BASE = {
    robot: (PHYS_SPECS[robot]["out_dir"], Path(PHYS_SPECS[robot]["base"]).name)
    for robot in ("franka", "kuka_allegro", "rizon4s_sharpa", "droid", "droid_fr3")
}


def _write(usd_dir, fname, sublayers, default_prim):
    path = usd_dir / fname
    missing = [s for s in sublayers if not (usd_dir / s).exists()]
    if missing:
        raise FileNotFoundError(f"Cannot compose {fname}: missing {missing}")
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    layer = stage.GetRootLayer()
    layer.subLayerPaths = sublayers
    layer.defaultPrim = default_prim
    # Isaac assets are Z-up at meter scale. A new layer leaves upAxis unset, which
    # composes as USD-default Y-up, so the robot loads rotated onto the wrong axis.
    layer.pseudoRoot.SetInfo("upAxis", "Z")
    layer.pseudoRoot.SetInfo("metersPerUnit", 1.0)
    # Fixed-base arm profiles pin the base (baseFixture="fixed") so the fabric
    # kinematics never sees a free root joint.
    prim = Sdf.CreatePrimInLayer(layer, Sdf.Path("/" + default_prim))
    prim.variantSelections["baseFixture"] = "fixed"
    # URDFImporter 3.0 adds a `Physics` variant set {mujoco,none,physics,physx}.
    # Pin physx so a profile never composes to `none` (no articulation / no
    # joints) if the base default ever changes or a stronger layer flips it.
    prim.variantSelections["Physics"] = "physx"
    layer.Save()
    print(f"    {fname} = {sublayers}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=writable_models_directory, required=True)
    models_dir = parser.parse_args().models_dir
    for robot, (subdir, base) in SINGLE_BASE.items():
        usd_dir = models_dir / "USD" / subdir
        phys = f"{robot}_physics_delta.usda"
        fab = f"{robot}_fabrics_delta.usda"
        rl = f"{robot}_rl_delta.usda"
        print(f"=== {robot} ===")
        default_prim = PHYS_SPECS[robot]["default_prim"]
        # The simulation-only delta joins the simulated profiles, as in <robot>_physics.usd.
        sim = [PHYS_SPECS[robot]["sim_delta"]] if PHYS_SPECS[robot].get("sim_delta") else []
        # The appearance delta (droid) joins every profile directly above the base.
        look = (
            [PHYS_SPECS[robot]["appearance_delta"]]
            if PHYS_SPECS[robot].get("appearance_delta")
            else []
        )
        _write(usd_dir, f"{robot}_fabric.usd", [fab, phys, *look, base], default_prim)
        _write(usd_dir, f"{robot}_rl.usd", [rl, phys, *sim, *look, base], default_prim)
        _write(usd_dir, f"{robot}_full.usd", [rl, fab, phys, *sim, *look, base], default_prim)
        # The spawn profile (droid_fr3): the simulation and appearance deltas over the base, no
        # physics delta, for a simulator that brings its own drives.
        if PHYS_SPECS[robot].get("spawn_profile"):
            _write(usd_dir, PHYS_SPECS[robot]["spawn_profile"], [*sim, *look, base], default_prim)


if __name__ == "__main__":
    main()
