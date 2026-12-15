"""Build per-robot physics tuning delta USD layers.

Overrides drive gains (stiffness / damping / type / maxForce) and articulation
solver settings on top of a base robot USD, sourced from the upstream Isaac Lab
/ dextrah ArticulationCfg for each robot.

UNIT CONVERSION (critical): the source ArticulationCfg gains are specified
per-RADIAN (Isaac Lab / PhysX tensor convention). USD angular drives store
stiffness/damping per-DEGREE, so revolute gains are divided by 180/pi.
Prismatic drives and effort/force limits are unit-for-unit.

Output per robot (next to the base USD):
  <robot>_physics_delta.usda  -- pure `over` layer (drive + solver overrides)
  <robot>_physics.usd         -- subLayers = [<delta>, <base>]
"""

import argparse
import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from fabrics_sim.utils.path_utils import writable_models_directory

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "src" / "fabrics_sim" / "robot_configs"
DEG_PER_RAD = 180.0 / math.pi

# Per-rigid-body-link properties (Isaac Lab / dextrah RigidBodyPropertiesCfg),
# authored on EVERY rigid body in the articulation tree. Matches the upstream
# ArticulationCfg (e.g. dextrah KUKA_ALLEGRO_CFG): gravity off, no artificial damping,
# and high velocity / depenetration ceilings, applied uniformly to all robots.
RIGID_PROPS = {
    "disableGravity": True,
    "retainAccelerations": True,
    "linearDamping": 0.0,
    "angularDamping": 0.0,
    "maxLinearVelocity": 1000.0,
    "maxAngularVelocity": 1000.0,
    "maxDepenetrationVelocity": 1000.0,
}


def _stamp_up_axis(layer):
    """Mark a generated layer Z-up at meter scale (Isaac convention).

    A fresh Sdf layer leaves upAxis unset, which composes as USD-default Y-up;
    loading such a delta/profile as a root layer then rotates the Z-up robot
    onto the wrong axis. Stamp it so any layer is safe to open standalone.
    """
    layer.pseudoRoot.SetInfo("upAxis", "Z")
    layer.pseudoRoot.SetInfo("metersPerUnit", 1.0)


def _kuka_hand_gains():
    gains = {}
    for finger in ("index", "middle", "ring", "thumb"):
        for idx in range(4):
            gains[f"{finger}_joint_{idx}"] = (3.0, 0.1, 0.5)
    return gains


def _rizon_gains():
    # dextrah RIZON4S_SHARPA_CFG: (stiffness, damping, effort), per-radian SI.
    gains = {
        "joint1": (300.0, 45.0, 123.0),
        "joint2": (300.0, 45.0, 123.0),
        "joint3": (300.0, 45.0, 64.0),
        "joint4": (300.0, 45.0, 64.0),
        "joint5": (100.0, 20.0, 39.0),
        "joint6": (50.0, 15.0, 39.0),
        "joint7": (25.0, 15.0, 39.0),
    }
    hand_effort = {
        "right_thumb_CMC_FE": 3.3,
        "right_thumb_CMC_AA": 3.3,
        "right_thumb_MCP_FE": 1.864,
        "right_thumb_MCP_AA": 1.864,
        "right_thumb_IP": 0.638,
        "right_index_MCP_FE": 1.864,
        "right_index_MCP_AA": 1.864,
        "right_index_PIP": 0.638,
        "right_index_DIP": 0.189369,
        "right_middle_MCP_FE": 1.864,
        "right_middle_MCP_AA": 1.864,
        "right_middle_PIP": 0.638,
        "right_middle_DIP": 0.189369,
        "right_ring_MCP_FE": 1.864,
        "right_ring_MCP_AA": 1.864,
        "right_ring_PIP": 0.638,
        "right_ring_DIP": 0.189369,
        "right_pinky_CMC": 0.5285,
        "right_pinky_MCP_FE": 1.864,
        "right_pinky_MCP_AA": 1.864,
        "right_pinky_PIP": 0.638,
        "right_pinky_DIP": 0.189369,
    }
    for joint, effort in hand_effort.items():
        gains[joint] = (3.0, 0.1, effort)  # uniform hand stiffness/damping
    return gains


def _rizon_init():
    return {
        "joint1": -1.4486,
        "joint2": -0.9948,
        "joint3": 1.3963,
        "joint4": 1.8151,
        "joint5": 0.3491,
        "joint6": 0.7505,
        "joint7": -1.7802,
        "right_thumb_CMC_FE": 1.5700,
        "right_thumb_CMC_AA": -0.3489,
    }


def _droid_gains():
    # IsaacLab FRANKA_ROBOTIQ_GRIPPER_CFG mapped to our robotiq_* joint names.
    # Passive close-loop joints (knuckles / outer) are left undriven (the cfg
    # sets their PD to zero), so they keep the base values.
    gains = {}
    for j in ("panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4"):
        gains[j] = (1100.0, 80.0, 5200.0)
    for j in ("panda_joint5", "panda_joint6", "panda_joint7"):
        gains[j] = (1000.0, 80.0, 720.0)
    gains["robotiq_finger_joint"] = (17.0, 0.02, 1650.0)  # gripper_drive
    for j in ("robotiq_left_inner_finger_joint", "robotiq_right_inner_finger_joint"):
        gains[j] = (0.2, 0.001, 50.0)  # gripper_finger
    return gains


def _droid_init():
    return {
        "panda_joint1": 0.0,
        "panda_joint2": -0.569,
        "panda_joint3": 0.0,
        "panda_joint4": -2.810,
        "panda_joint5": 0.0,
        "panda_joint6": 3.037,
        "panda_joint7": 0.741,
    }


def _robot_config(robot_name):
    with open(CONFIG_DIR / f"{robot_name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["robot"]


def _config_default_init(robot_name):
    cfg = _robot_config(robot_name)
    names = []
    for bp in cfg.get("body_parts", []):
        names += bp.get("joint_names", []) or []
    default = cfg.get("default_config_rad") or []
    return dict(zip(names, default))


def _urdf_gains(urdf_rel, models_dir: Path):
    root = ET.parse(models_dir / "urdf" / urdf_rel).getroot()
    gains = {}
    for joint in root.findall("joint"):
        if joint.get("type") == "fixed":
            continue
        limit = joint.find("limit")
        dynamics = joint.find("dynamics")
        effort = None
        if limit is not None and limit.get("effort") is not None:
            effort = float(limit.get("effort"))
        stiffness = 0.0
        damping = 0.0
        if dynamics is not None:
            stiffness = float(dynamics.get("stiffness", 0.0))
            damping = float(dynamics.get("damping", 0.0))
        gains[joint.get("name")] = (stiffness, damping, effort)
    return gains


SPECS = {
    "franka": {
        "default_prim": "franka",
        # No-spheres physics base: the fabric collision spheres in
        # franka_with_spheres.usd are geometry for the fabric, not PhysX
        # colliders, and destabilize the articulation if simulated.
        "base": "franka_sim/franka_sim.usd",
        "out_dir": "franka_sim",
        "root_link": "panda_link0",
        "source": "IsaacLab FRANKA_PANDA_CFG",
        "articulation": {
            "solverPositionIterationCount": 8,
            "solverVelocityIterationCount": 0,
            "enabledSelfCollisions": True,
        },
        # IsaacLab FRANKA_PANDA_CFG init_state.joint_pos (radians / meters).
        "init_pos": {
            "panda_joint1": 0.0,
            "panda_joint2": -0.569,
            "panda_joint3": 0.0,
            "panda_joint4": -2.810,
            "panda_joint5": 0.0,
            "panda_joint6": 3.037,
            "panda_joint7": 0.741,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        },
        "gains": {
            "panda_joint1": (80.0, 4.0, 87.0),
            "panda_joint2": (80.0, 4.0, 87.0),
            "panda_joint3": (80.0, 4.0, 87.0),
            "panda_joint4": (80.0, 4.0, 87.0),
            "panda_joint5": (80.0, 4.0, 12.0),
            "panda_joint6": (80.0, 4.0, 12.0),
            "panda_joint7": (80.0, 4.0, 12.0),
            "panda_finger_joint1": (2000.0, 100.0, 200.0),
            "panda_finger_joint2": (2000.0, 100.0, 200.0),
        },
    },
    "kuka_allegro": {
        "default_prim": "kuka_allegro",
        "base": "kuka_allegro_sim/kuka_allegro_sim.usd",
        "out_dir": "kuka_allegro_sim",
        "root_link": "iiwa7_link_0",
        "source": "dex KUKA_ALLEGRO_CFG",
        "articulation": {
            "solverPositionIterationCount": 8,
            "solverVelocityIterationCount": 0,
            "enabledSelfCollisions": True,
            "sleepThreshold": 0.005,
            "stabilizationThreshold": 0.0005,
        },
        # dextrah KUKA_ALLEGRO_CFG init_state.joint_pos (radians); all zero
        # except thumb_joint_0.
        "init_pos": {"thumb_joint_0": 0.5},
        "gains": {
            "iiwa7_joint_1": (300.0, 45.0, 300.0),
            "iiwa7_joint_2": (300.0, 45.0, 300.0),
            "iiwa7_joint_3": (300.0, 45.0, 300.0),
            "iiwa7_joint_4": (300.0, 45.0, 300.0),
            "iiwa7_joint_5": (100.0, 20.0, 300.0),
            "iiwa7_joint_6": (50.0, 15.0, 300.0),
            "iiwa7_joint_7": (25.0, 15.0, 300.0),
            **_kuka_hand_gains(),
        },
    },
    "rizon4s_sharpa": {
        "default_prim": "rizon4s_sharpa",
        "base": "rizon4s_sharpa/rizon4s_sharpa.usd",
        "out_dir": "rizon4s_sharpa",
        "root_link": "base_link",
        "source": "dextrah RIZON4S_SHARPA_V2_CFG (Flexiv Rizon4s + Sharpa)",
        "articulation": {
            "solverPositionIterationCount": 8,
            "solverVelocityIterationCount": 0,
            "enabledSelfCollisions": True,
            "sleepThreshold": 0.005,
            "stabilizationThreshold": 0.0005,
        },
        "init_pos": _rizon_init(),
        "gains": _rizon_gains(),
    },
    "droid": {
        "default_prim": "droid",
        "base": "droid_sim/droid_robotiq.usd",
        "out_dir": "droid_sim",
        # The arm and gripper materials (build_droid_appearance_delta.py), which every Droid
        # profile composes directly above its base.
        "appearance_delta": "droid_appearance_delta.usda",
        "root_link": "base_link",
        "source": "IsaacLab FRANKA_ROBOTIQ_GRIPPER_CFG (Franka Panda + Robotiq 2F-85)",
        "articulation": {
            "solverPositionIterationCount": 8,
            "solverVelocityIterationCount": 0,
            "enabledSelfCollisions": True,
        },
        "init_pos": _droid_init(),
        "gains": _droid_gains(),
    },
    "franka_high_pd": {
        "default_prim": "franka",
        "base": "franka_sim/franka_sim.usd",
        "out_dir": "franka_sim",
        "delta_name": "franka_physics_high_pd_delta.usda",
        "comp_name": "franka_physics_high_pd.usd",
        "root_link": "panda_link0",
        "source": "IsaacLab FRANKA_PANDA_HIGH_PD_CFG (stiffer PD for tracking)",
        "articulation": {
            "solverPositionIterationCount": 8,
            "solverVelocityIterationCount": 0,
            "enabledSelfCollisions": True,
        },
        "init_pos": {
            "panda_joint1": 0.0,
            "panda_joint2": -0.569,
            "panda_joint3": 0.0,
            "panda_joint4": -2.810,
            "panda_joint5": 0.0,
            "panda_joint6": 3.037,
            "panda_joint7": 0.741,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        },
        "gains": {
            "panda_joint1": (400.0, 80.0, 87.0),
            "panda_joint2": (400.0, 80.0, 87.0),
            "panda_joint3": (400.0, 80.0, 87.0),
            "panda_joint4": (400.0, 80.0, 87.0),
            "panda_joint5": (400.0, 80.0, 12.0),
            "panda_joint6": (400.0, 80.0, 12.0),
            "panda_joint7": (400.0, 80.0, 12.0),
            "panda_finger_joint1": (2000.0, 100.0, 200.0),
            "panda_finger_joint2": (2000.0, 100.0, 200.0),
        },
    },
}

# droid_fr3 builds on the stock Droid with the FR3 plant delta over it and differs from the droid
# spec in its base, its spawn delta and its home pose only.
# A deep copy: the derived spec must not share the gains and articulation dicts with the stock
# Droid, so an in-place edit of either spec stays its own.
SPECS["droid_fr3"] = {
    **copy.deepcopy(SPECS["droid"]),
    "base": "droid_sim/droid_fr3_robotiq.usd",
    # Roots the articulation on the world fixed joint so a simulator pins the base. The fabric
    # profile leaves it out: the fabric's USD parser needs the root on a link.
    "sim_delta": "droid_fr3_spawn_delta.usda",
    # The USD a simulator spawns: the sim delta and the appearance delta over the base, with no
    # physics delta, for a simulator that brings its own drives.
    "spawn_profile": "droid_fr3_spawn.usd",
    # The bench home pose of droid_fr3.yaml, which the fabric anchors its cspace attractor to, so
    # a simulator's reset and the fabric agree. The stock droid keeps the Isaac Lab Franka cfg
    # pose.
    "init_pos": _config_default_init("droid_fr3"),
}


def _drive_joint_map(base_path):
    """name -> (Sdf.Path, axis) for every drive joint in the base USD."""
    stage = Usd.Stage.Open(str(base_path))
    out = {}
    for prim in stage.Traverse():
        tn = prim.GetTypeName()
        if tn == "PhysicsRevoluteJoint":
            out[prim.GetName()] = (prim.GetPath(), "angular")
        elif tn == "PhysicsPrismaticJoint":
            out[prim.GetName()] = (prim.GetPath(), "linear")
    return stage, out


def _author_collision_approximation_variants(stage: Usd.Stage) -> None:
    """Keep imported cooking by default; override only collision meshes on request."""
    meshes = []
    instance_roots = set()
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        meshes.append(prim.GetPath())
        parent = prim.GetParent()
        while parent:
            if parent.IsInstance():
                instance_roots.add(parent.GetPath())
            parent = parent.GetParent()

    variants = stage.GetDefaultPrim().GetVariantSets().AddVariantSet("collisionApproximation")
    for approximation in ("authored", "convexHull", "convexDecomposition"):
        variants.AddVariant(approximation)
        variants.SetVariantSelection(approximation)
        with variants.GetVariantEditContext():
            if approximation == "authored":
                continue
            # Instance proxies cannot receive per-mesh opinions. De-instance only
            # these wrappers in the requested variant; the default stays shared.
            for path in sorted(instance_roots):
                stage.OverridePrim(path).SetInstanceable(False)
            for path in meshes:
                UsdPhysics.MeshCollisionAPI.Apply(stage.OverridePrim(path)).CreateApproximationAttr(
                    approximation
                )
    variants.SetVariantSelection("authored")


def build_robot(name, spec, models_dir: Path):
    base_path = models_dir / "USD" / spec["base"]
    if not base_path.exists():
        raise SystemExit(f"{name}: base USD not found: {base_path}")
    out_dir = models_dir / "USD" / spec["out_dir"]
    delta_path = out_dir / spec.get("delta_name", f"{name}_physics_delta.usda")
    comp_path = out_dir / spec.get("comp_name", f"{name}_physics.usd")

    base_stage, joints = _drive_joint_map(base_path)
    if base_stage.GetDefaultPrim().GetName() != spec["default_prim"]:
        raise ValueError(f"{base_path}: expected default prim {spec['default_prim']}")
    gains = dict(spec.get("gains") or {})
    if spec.get("gains_from_urdf"):
        gains.update(_urdf_gains(spec["gains_from_urdf"], models_dir))
    if not gains:
        raise ValueError(f"{name}: physics spec has no drive gains")
    base_rel = (
        Path(spec["base"]).name
        if Path(spec["base"]).parent == Path(spec["out_dir"])
        else Path("..") / spec["base"]
    )

    # Author the delta with the base temporarily sublayered so prim paths/types
    # resolve, then strip the sublayer to leave a pure override layer.
    if delta_path.exists():
        delta_path.unlink()
    delta = Sdf.Layer.CreateNew(str(delta_path))
    delta.defaultPrim = spec["default_prim"]
    delta.subLayerPaths = [str(base_rel)]
    stage = Usd.Stage.Open(delta)
    stage.SetEditTarget(stage.GetRootLayer())

    rows = []
    missing = []
    for jname, (stiff_native, damp_native, effort) in gains.items():
        if jname not in joints:
            missing.append(jname)
            continue
        jpath, axis = joints[jname]
        if axis == "angular":
            stiff = stiff_native / DEG_PER_RAD
            damp = damp_native / DEG_PER_RAD
            conv = "/deg"
        else:
            stiff = stiff_native
            damp = damp_native
            conv = "SI"
        # Physics delta is gains/effort/solver ONLY -- no pose. The home pose
        # lives in higher layers: the fabric default config (PD targets) in the
        # fabrics delta, and the ArticulationCfg init_state in the RL delta.
        prim = stage.OverridePrim(jpath)
        prim.CreateAttribute(f"drive:{axis}:physics:type", Sdf.ValueTypeNames.Token).Set("force")
        prim.CreateAttribute(f"drive:{axis}:physics:stiffness", Sdf.ValueTypeNames.Float).Set(stiff)
        prim.CreateAttribute(f"drive:{axis}:physics:damping", Sdf.ValueTypeNames.Float).Set(damp)
        if effort is not None:
            prim.CreateAttribute(f"drive:{axis}:physics:maxForce", Sdf.ValueTypeNames.Float).Set(
                float(effort)
            )
        rows.append((jname, axis, stiff_native, damp_native, stiff, damp, effort, conv))

    # Articulation solver / self-collision settings. The structural baseFixture
    # variants both root on the base link; fixed mode also composes the world
    # FixedJoint `base_fixture_world_joint` as a pin. Author on both prims so old
    # assets or manually-authored legacy variants still get solver settings.
    root_link_path = base_stage.GetDefaultPrim().GetPath().AppendChild(spec["root_link"])
    # root_link may be nested; fall back to a search by name.
    if not base_stage.GetPrimAtPath(root_link_path).IsValid():
        for p in base_stage.Traverse():
            if p.GetName() == spec["root_link"]:
                root_link_path = p.GetPath()
                break
    world_joint_path = base_stage.GetDefaultPrim().GetPath().AppendChild("base_fixture_world_joint")
    int_attrs = {"solverPositionIterationCount", "solverVelocityIterationCount"}
    for art_path in (root_link_path, world_joint_path):
        art_prim = stage.OverridePrim(art_path)
        art_prim.AddAppliedSchema("PhysxArticulationAPI")
        for key, val in spec["articulation"].items():
            if key in int_attrs:
                art_prim.CreateAttribute(f"physxArticulation:{key}", Sdf.ValueTypeNames.Int).Set(
                    int(val)
                )
            elif isinstance(val, bool):
                art_prim.CreateAttribute(f"physxArticulation:{key}", Sdf.ValueTypeNames.Bool).Set(
                    bool(val)
                )
            else:
                art_prim.CreateAttribute(f"physxArticulation:{key}", Sdf.ValueTypeNames.Float).Set(
                    float(val)
                )

    # Per-link rigid-body properties (RigidBodyPropertiesCfg) on every rigid body
    # in the articulation tree.
    bool_rb = {"disableGravity", "retainAccelerations"}
    n_rigid = 0
    for p in base_stage.Traverse():
        if not p.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        rb = stage.OverridePrim(p.GetPath())
        rb.AddAppliedSchema("PhysxRigidBodyAPI")
        for key, val in RIGID_PROPS.items():
            if key in bool_rb:
                rb.CreateAttribute(f"physxRigidBody:{key}", Sdf.ValueTypeNames.Bool).Set(bool(val))
            else:
                rb.CreateAttribute(f"physxRigidBody:{key}", Sdf.ValueTypeNames.Float).Set(
                    float(val)
                )
        n_rigid += 1

    _author_collision_approximation_variants(stage)

    delta.subLayerPaths = []  # strip base -> pure override delta
    _stamp_up_axis(delta)
    delta.Save()

    # Composed asset: physics delta (strong) over the base.
    if comp_path.exists():
        comp_path.unlink()
    comp = Sdf.Layer.CreateNew(str(comp_path))
    # Compose strong->weak.
    comp_layers = [delta_path.name]
    # A simulation-only delta (droid_fr3) composes into the physics, RL and full profiles.
    if spec.get("sim_delta"):
        comp_layers.append(spec["sim_delta"])
    # The appearance delta (droid) only binds materials, so it sits directly above the base.
    if spec.get("appearance_delta"):
        comp_layers.append(spec["appearance_delta"])
    comp_layers.append(str(base_rel))
    comp.subLayerPaths = comp_layers
    comp.defaultPrim = spec["default_prim"]
    _stamp_up_axis(comp)
    comp.Save()

    print(f"\n=== {name}  ({spec['source']}) ===")
    print(f"  base : {spec['base']}")
    print(f"  delta: {delta_path.relative_to(models_dir)}")
    print(f"  comp : {comp_path.relative_to(models_dir)}")
    if missing:
        print(f"  WARNING missing joints (not in base USD): {missing}")
    print(f"  {'joint':22s} {'axis':7s} {'usd(stiff/damp)':>20s} {'effort':>7s}")
    for jn, axis, sn, dn, su, du, ef, conv in rows:
        ef_s = f"{ef:7.1f}" if ef is not None else " (base)"
        print(f"  {jn:22s} {axis:7s} {su:9.5f}/{du:<9.5f} {ef_s}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=writable_models_directory, required=True)
    models_dir = parser.parse_args().models_dir
    for name, spec in SPECS.items():
        build_robot(name, spec, models_dir)


if __name__ == "__main__":
    main()
