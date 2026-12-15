"""Build per-robot RL delta: the ArticulationCfg reset/home pose.

Encodes each robot's upstream ArticulationCfg ``init_state.joint_pos`` as the
initial joint state + PD targets, sourced from ``build_physics_delta.SPECS``
``init_pos`` (the same cfg the gains come from). Angular positions are converted
rad->deg (USD angular convention); prismatic stay in meters. This is the RL
layer's home. It is distinct from the fabric layer's fabric_config home unless the
spec takes it from the robot config, as droid_fr3 does.

Output (next to the base USD):  <robot>_rl_delta.usda
"""

import argparse
import math
import sys
from pathlib import Path

from pxr import Sdf, Usd

from fabrics_sim.utils.path_utils import writable_models_directory

ROOT = Path(__file__).resolve().parents[1]
DEG_PER_RAD = 180.0 / math.pi

sys.path.insert(0, str(ROOT / "scripts"))
from build_physics_delta import SPECS as PHYS_SPECS  # noqa: E402

SKIP = {"franka_high_pd"}  # gains variant of franka, same robot/init


def build_robot(name, spec, models_dir: Path):
    init = spec.get("init_pos") or {}
    if not init:
        raise ValueError(f"{name}: RL spec has no init_pos")
    base = Usd.Stage.Open(str(models_dir / "USD" / spec["base"]))
    joints = {
        p.GetName(): (
            p.GetPath(),
            "angular" if p.GetTypeName() == "PhysicsRevoluteJoint" else "linear",
        )
        for p in base.Traverse()
        if p.GetTypeName() in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint")
    }
    out_dir = models_dir / "USD" / spec["out_dir"]
    delta_path = out_dir / f"{name}_rl_delta.usda"
    base_rel = (
        Path(spec["base"]).name
        if Path(spec["base"]).parent == Path(spec["out_dir"])
        else Path("..") / spec["base"]
    )

    if delta_path.exists():
        delta_path.unlink()
    delta = Sdf.Layer.CreateNew(str(delta_path))
    delta.subLayerPaths = [str(base_rel)]
    stage = Usd.Stage.Open(delta)
    stage.SetEditTarget(stage.GetRootLayer())

    authored, missing = 0, []
    for jname, val_rad in init.items():
        if jname not in joints:
            missing.append(jname)
            continue
        jpath, axis = joints[jname]
        v = val_rad * DEG_PER_RAD if axis == "angular" else float(val_rad)
        jp = stage.OverridePrim(jpath)
        jp.CreateAttribute(f"drive:{axis}:physics:targetPosition", Sdf.ValueTypeNames.Float).Set(v)
        jp.CreateAttribute(f"state:{axis}:physics:position", Sdf.ValueTypeNames.Float).Set(v)
        jp.CreateAttribute(f"state:{axis}:physics:velocity", Sdf.ValueTypeNames.Float).Set(0.0)
        authored += 1

    delta.subLayerPaths = []
    delta.defaultPrim = spec["default_prim"]
    # Z-up at meter scale (Isaac); an unset upAxis composes as USD-default Y-up.
    delta.pseudoRoot.SetInfo("upAxis", "Z")
    delta.pseudoRoot.SetInfo("metersPerUnit", 1.0)
    delta.Save()
    print(f"=== {name}: {authored} RL init-pose joints -> {delta_path.relative_to(models_dir)}")
    if missing:
        print(f"    WARNING missing joints: {missing[:8]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=writable_models_directory, required=True)
    models_dir = parser.parse_args().models_dir
    for name, spec in PHYS_SPECS.items():
        if name in SKIP:
            continue
        build_robot(name, spec, models_dir)


if __name__ == "__main__":
    main()
