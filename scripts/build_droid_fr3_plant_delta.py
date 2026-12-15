"""Build the droid_fr3 USD layers over the stock Droid: the FR3 plant and the simulator spawn.

droid_fr3 is the stock Droid USD (Franka Panda import + Robotiq 2F-85) with the plant of the FR3
arm on the real bench. This script writes two pure `over` layers in droid_sim/ and the two
compositions that use them:

  droid_fr3_plant_delta.usda, over droid_robotiq.usd:
    * the FR3 joint position limits on panda_joint1..7, the hard limits in degrees and the URDF
      safety-controller limits in radians, as an import of droid_fr3_robotiq.urdf authors them
    * the FR3 link masses on panda_link0..7. The centres of mass and inertia tensors stay the
      stock Droid's: franka_description's fr3 tensors are an about-origin export written where
      URDF expects about-CoM (panda_link7 composes to a 0.9 mm radius of gyration) and its
      link7 centre of mass sits behind joint 7, so neither is a usable plant value
    * PhysxMimicJointAPI on the five Robotiq mimic joints. The base authors them with
      NewtonMimicAPI only, which PhysX ignores, leaving the finger joints as free DOFs.

  droid_fr3_spawn_delta.usda, over droid_fr3_robotiq.usd, in the baseFixture=fixed variant where
  the base authors its own world pin, so a floating base keeps its root on panda_link0:
    * the articulation root on base_fixture_world_joint instead of panda_link0, with the joint's
      180 degree yaw moved from its world side to its link side. PhysX otherwise simulates a
      floating base that throws the arm on reset, and Newton's importer anchors a root joint at
      the spawn pose only when its world side is the identity. link0's pose is unchanged.

  droid_fr3_robotiq.usd = [droid_fr3_plant_delta.usda, droid_robotiq.usd], the base the droid_fr3
    deltas and profiles build on.
    droid_fr3_robotiq.usd], the plant a simulator
    spawns with its own drives. The droid_fr3 physics, RL and full profiles compose the spawn delta
    too. The fabric profile leaves it out because the fabric's USD parser expects the articulation
    root on a link.

Usage:
    python scripts/build_droid_fr3_plant_delta.py --models-dir /path/to/writable/models
"""

import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdPhysics

from fabrics_sim.utils.path_utils import writable_models_directory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_droid_fr3_urdfs import FR3_JOINT_LIMITS_RAD  # noqa: E402

BASE_NAME = "droid_robotiq.usd"
PLANT_DELTA_NAME = "droid_fr3_plant_delta.usda"
SPAWN_DELTA_NAME = "droid_fr3_spawn_delta.usda"
FR3_BASE_NAME = "droid_fr3_robotiq.usd"
DEFAULT_PRIM = "droid"

# panda_link0..7 masses (kg) from franka_description 796e9a0078, robots/fr3/inertials.yaml. The
# yaml's centres of mass and inertia tensors stay unauthored, the module docstring says why.
FR3_LINK_MASSES_KG = (
    2.3966,
    2.9274653454,
    2.9355370338,
    2.2449013699,
    2.6155955791,
    2.3271207594,
    1.8170376524,
    0.6271432862,
)

# PhysX mimic constraint stiffness, the PhysxMimicJointAPI values of droid_robotiq.usd before its
# Newton re-export (fabrics-sim bcec51621).
MIMIC_NATURAL_FREQUENCY_HZ = 25.0
MIMIC_DAMPING_RATIO = 0.005

ROOT_LINK = "panda_link0"
WORLD_FIXED_JOINT = "base_fixture_world_joint"
BASE_FIXTURE = "baseFixture"
# 180 degrees about z, the yaw between the world and the robot base.
YAW_180 = Gf.Quatf(0.0, 0.0, 0.0, 1.0)
IDENTITY = Gf.Quatf(1.0, 0.0, 0.0, 0.0)


def _stamp_up_axis(layer):
    layer.pseudoRoot.SetInfo("upAxis", "Z")
    layer.pseudoRoot.SetInfo("metersPerUnit", 1.0)


def _new_layer(path, sublayers=()):
    if path.exists():
        path.unlink()
    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths = list(sublayers)
    layer.defaultPrim = DEFAULT_PRIM
    _stamp_up_axis(layer)
    return layer


def _unique_paths(stage, predicate):
    """Name to path of every prim matching predicate, refusing names that repeat."""
    paths = {}
    for prim in stage.Traverse():
        if not predicate(prim):
            continue
        if prim.GetName() in paths:
            raise ValueError(f"{BASE_NAME}: more than one {prim.GetName()}")
        paths[prim.GetName()] = prim.GetPath()
    return paths


def _urdf_mimics(urdf_path: Path) -> dict[str, tuple[str, float, float]]:
    """Mimic joint name to (master joint name, multiplier, offset), from the stock Droid URDF."""
    mimics = {}
    for joint in ET.parse(urdf_path).getroot().findall("joint"):
        mimic = joint.find("mimic")
        if mimic is not None:
            mimics[joint.get("name")] = (
                mimic.get("joint"),
                float(mimic.get("multiplier", "1")),
                float(mimic.get("offset", "0")),
            )
    return mimics


def _set_float(spec, name, value):
    attr = Sdf.AttributeSpec(spec, name, Sdf.ValueTypeNames.Float)
    attr.default = float(value)


def _set_quat(spec, name, value):
    attr = Sdf.AttributeSpec(spec, name, Sdf.ValueTypeNames.Quatf)
    attr.default = value


def _set_bool(spec, name, value):
    attr = Sdf.AttributeSpec(spec, name, Sdf.ValueTypeNames.Bool)
    attr.default = bool(value)


def build_plant_delta(
    joints: dict[str, Sdf.Path], links: dict[str, Sdf.Path], output: Path, urdf_path: Path
) -> tuple[int, int, int]:
    """Write the FR3 plant delta and return the number of joints, links and mimics it corrects."""
    delta = _new_layer(output)

    def over(path):
        return Sdf.CreatePrimInLayer(delta, path)

    for index, (lower_rad, upper_rad) in enumerate(FR3_JOINT_LIMITS_RAD, start=1):
        spec = over(joints[f"panda_joint{index}"])
        _set_float(spec, "physics:lowerLimit", math.degrees(lower_rad))
        _set_float(spec, "physics:upperLimit", math.degrees(upper_rad))
        _set_float(spec, "urdf:safety_controller:soft_lower_limit", lower_rad)
        _set_float(spec, "urdf:safety_controller:soft_upper_limit", upper_rad)

    for index, mass_kg in enumerate(FR3_LINK_MASSES_KG):
        _set_float(over(links[f"panda_link{index}"]), "physics:mass", mass_kg)

    mimics = _urdf_mimics(urdf_path)
    for name, (master, multiplier, offset) in mimics.items():
        spec = over(joints[name])
        spec.SetInfo(
            "apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysxMimicJointAPI:rotZ"])
        )
        # PhysX enforces mimic + gearing * master + offset = 0, the URDF mimic = multiplier *
        # master + offset, so both URDF terms change sign.
        _set_float(spec, "physxMimicJoint:rotZ:gearing", -multiplier)
        # Adding 0.0 turns the -0.0 of a zero offset into 0.0.
        _set_float(spec, "physxMimicJoint:rotZ:offset", -offset + 0.0)
        _set_float(spec, "physxMimicJoint:rotZ:naturalFrequency", MIMIC_NATURAL_FREQUENCY_HZ)
        _set_float(spec, "physxMimicJoint:rotZ:dampingRatio", MIMIC_DAMPING_RATIO)
        reference = Sdf.RelationshipSpec(spec, "physxMimicJoint:rotZ:referenceJoint")
        reference.targetPathList.explicitItems = [joints[master]]

    delta.Save()
    return len(FR3_JOINT_LIMITS_RAD), len(FR3_LINK_MASSES_KG), len(mimics)


def build_spawn_delta(
    joints: dict[str, Sdf.Path], links: dict[str, Sdf.Path], output: Path
) -> None:
    """Write the spawn delta that roots the fixed-base articulation on the world fixed joint."""
    delta = _new_layer(output)
    robot = Sdf.CreatePrimInLayer(delta, f"/{DEFAULT_PRIM}")
    robot.variantSetNameList.prependedItems = [BASE_FIXTURE]
    fixed = Sdf.VariantSpec(Sdf.VariantSetSpec(robot, BASE_FIXTURE), "fixed").primSpec

    def over_fixed(path):
        relative = path.MakeRelativePath(robot.path)
        return Sdf.CreatePrimInLayer(delta, fixed.path.AppendPath(relative))

    # Isaac Lab resolves one articulation root per robot, so the Newton root API goes too.
    over_fixed(links[ROOT_LINK]).SetInfo(
        "apiSchemas",
        Sdf.TokenListOp.Create(
            deletedItems=["PhysicsArticulationRootAPI", "NewtonArticulationRootAPI"]
        ),
    )
    world_joint = over_fixed(joints[WORLD_FIXED_JOINT])
    world_joint.SetInfo(
        "apiSchemas",
        Sdf.TokenListOp.Create(
            prependedItems=["PhysicsArticulationRootAPI", "NewtonArticulationRootAPI"]
        ),
    )
    # The root's Newton opinion moves with the root: Newton reads self-collision from the
    # articulation-root prim alone and defaults it to on, where the stock Droid's root turns
    # it off.
    _set_bool(world_joint, "newton:selfCollisionEnabled", False)
    _set_quat(world_joint, "physics:localRot0", IDENTITY)
    _set_quat(world_joint, "physics:localRot1", YAW_180)
    delta.Save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=writable_models_directory, required=True)
    args = parser.parse_args()
    usd_dir = args.models_dir / "USD" / "droid_sim"
    base = usd_dir / BASE_NAME
    plant_delta = usd_dir / PLANT_DELTA_NAME
    spawn_delta = usd_dir / SPAWN_DELTA_NAME
    fr3_base = usd_dir / FR3_BASE_NAME
    if not base.exists():
        raise SystemExit(f"base USD not found (regen it first): {base}")
    stage = Usd.Stage.Open(str(base))
    if stage.GetDefaultPrim().GetName() != DEFAULT_PRIM:
        raise ValueError(f"{base}: expected default prim {DEFAULT_PRIM}")
    joints = _unique_paths(stage, lambda prim: prim.IsA(UsdPhysics.Joint))
    links = _unique_paths(stage, lambda prim: prim.HasAPI(UsdPhysics.RigidBodyAPI))

    num_joints, num_links, num_mimics = build_plant_delta(
        joints, links, plant_delta, args.models_dir / "urdf" / "droid" / "droid_robotiq.urdf"
    )
    build_spawn_delta(joints, links, spawn_delta)
    _new_layer(fr3_base, (plant_delta.name, base.name)).Save()

    print("\n=== droid_fr3 plant ===")
    print(f"  {fr3_base} = [{plant_delta.name}, {base.name}]")
    print(f"  {spawn_delta}: the spawn profile composes it (build_profiles.py)")
    print(f"  {num_joints} joint limits, {num_links} link masses, {num_mimics} PhysX mimics")


if __name__ == "__main__":
    main()
