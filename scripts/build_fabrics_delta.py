"""Build per-robot fabrics delta: collision-sphere / control-point FK frames + fabric-home pose.

Collision spheres and palm/control points are authored as PURE-VISUAL prims (an
``Xform`` tagged ``fabrics:offsetFrame``) nested under their parent -- a real link
OR an earlier baked frame -- carrying the URDF fixed-joint local pose. They have
NO physics APIs / joints, so:

  * Isaac GUI: they add ZERO articulation links (PhysX only simulates the ~115
    real links, not the ~140 spheres), so Play is fast; the sphere geometry is
    a single shared unit-sphere prototype instanced+scaled per frame, so it also
    renders cheaply while staying visible for validation.
  * fabric runtime: ``import_usd._synthesize_offset_frames`` reconstructs each as
    a massless fixed-joint FK frame at parse time (via Newton ``add_link``), so
    the fabric's kinematics + taskmaps -- which FK these frames by name -- are
    unchanged. (This is the offset-frame mechanism; we can use it again because
    the fabric parse moved to Newton, whose ``add_usd`` handles leaf frames --
    the warp.sim 1.6 leaf-drop that forced real links no longer applies.)

The delta also encodes the fabric ``default_config_rad`` as PD targets (and
matching initial state) -- the home pose the fabric drives to.

Sources:
  * per-sphere parent link + center: the fixed-joint offsets in the with-spheres
    URDF (the sphere-model carrier).
  * ordered sphere set/radii: ``$MODELS_DIR/collision_spheres/<robot>.usda``.
  * fabric home: ``default_config_rad`` in the robot_config.

Output (next to the base USD):  <robot>_fabrics_delta.usda
"""

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from fabrics_sim.utils.path_utils import writable_models_directory
from fabrics_sim.utils.usd_collision_spheres import read_collision_spheres

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "src" / "fabrics_sim" / "robot_configs"
DEG_PER_RAD = 180.0 / math.pi

SPHERE_COLOR = (0.2, 0.55, 1.0)
SPHERE_OPACITY = 0.35


SPECS = {
    "franka": {
        "default_prim": "franka",
        "base": "franka_sim/franka_sim.usd",
        "out_dir": "franka_sim",
        "spheres_urdf": "franka/franka_with_spheres.urdf",
        # Extra non-sphere/non-palm FK frames the legacy asset carried that the
        # OEM URDF lacks. Baked as offset markers so the synthesized FK link set
        # matches the golden (base_link is instead added to franka.urdf).
        "extra_frames": ["panda_leftfingertip", "panda_rightfingertip"],
    },
    "kuka_allegro": {
        "default_prim": "kuka_allegro",
        "base": "kuka_allegro_sim/kuka_allegro_sim.usd",
        "out_dir": "kuka_allegro_sim",
        "spheres_urdf": "kuka_allegro/kuka_allegro.urdf",
    },
    "rizon4s_sharpa": {
        "default_prim": "rizon4s_sharpa",
        "base": "rizon4s_sharpa/rizon4s_sharpa.usd",
        "out_dir": "rizon4s_sharpa",
        "spheres_urdf": "rizon4s_sharpa/rizon4s_sharpa_spheres.urdf",
    },
    "droid": {
        "default_prim": "droid",
        "base": "droid_sim/droid_robotiq.usd",
        "out_dir": "droid_sim",
        "spheres_urdf": "droid/droid_robotiq.urdf",
    },
    # droid_fr3 builds on the stock Droid with the FR3 plant delta over it.
    "droid_fr3": {
        "default_prim": "droid",
        "base": "droid_sim/droid_fr3_robotiq.usd",
        "out_dir": "droid_sim",
        "spheres_urdf": "droid/droid_fr3_robotiq.urdf",
    },
}


def _fixed_joint_map(urdf_path):
    """{child_link: (parent_link, [x,y,z], [r,p,y])} for every fixed joint.

    The sphere-model URDF carries every fabric task frame (collision spheres,
    palm/control points) as a fixed-joint child of either a real link or another
    task frame; this map lets us walk those chains.
    """
    root = ET.parse(urdf_path).getroot()
    out = {}
    for j in root.findall("joint"):
        if j.get("type") != "fixed":
            continue
        child, parent = j.find("child"), j.find("parent")
        if child is None or parent is None:
            continue
        origin = j.find("origin")
        xyz = [0.0, 0.0, 0.0]
        rpy = [0.0, 0.0, 0.0]
        if origin is not None:
            if origin.get("xyz"):
                xyz = [float(v) for v in origin.get("xyz").split()]
            if origin.get("rpy"):
                rpy = [float(v) for v in origin.get("rpy").split()]
        out[child.get("link")] = (parent.get("link"), xyz, rpy)
    return out


def _control_frames(robot):
    """Palm/control point frame names from the robot_config body parts."""
    path = CONFIG_DIR / f"{robot}.yaml"
    if not path.exists():
        return []
    cfg = yaml.safe_load(open(path, encoding="utf-8"))["robot"]
    frames = []
    for bp in cfg.get("body_parts", []):
        frames += bp.get("palm_control_point_frames", []) or []
    return frames


def _mimic_joints(urdf_path):
    """{mimic_joint_name: (master, multiplier, offset)} from URDF <mimic> tags.

    URDF <mimic> has no native USD form; we bake it onto the joint prim so the
    fabric can re-bin the mimic DOF onto its master (e.g. robotiq gripper).
    """
    root = ET.parse(urdf_path).getroot()
    out = {}
    for j in root.findall("joint"):
        m = j.find("mimic")
        if m is None:
            continue
        out[j.get("name")] = (
            m.get("joint"),
            float(m.get("multiplier", 1.0)),
            float(m.get("offset", 0.0)),
        )
    return out


def _rpy_to_quatf(rpy):
    """URDF rpy -> Gf.Quatf for R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return Gf.Quatf(
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _fabric_home(robot):
    """{joint_name: target_rad} from the robot_config default_config_rad."""
    path = CONFIG_DIR / f"{robot}.yaml"
    if not path.exists():
        return {}
    cfg = yaml.safe_load(open(path, encoding="utf-8"))["robot"]
    names = []
    for bp in cfg.get("body_parts", []):
        names += bp.get("joint_names", [])
    default = cfg.get("default_config_rad")
    return dict(zip(names, default)) if default else {}


def _link_paths(base_path):
    stage = Usd.Stage.Open(str(base_path))
    paths = {}
    for p in stage.Traverse():  # prefer rigid-body links
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            paths.setdefault(p.GetName(), p.GetPath())
    for p in stage.Traverse():  # fall back to any frame
        paths.setdefault(p.GetName(), p.GetPath())
    return stage, paths


def build_robot(name, spec, models_dir: Path):
    base_path = models_dir / "USD" / spec["base"]
    radii = read_collision_spheres(Usd.Stage.Open(str(models_dir / "collision_spheres" / f"{name}.usda")))
    control = _control_frames(name)  # palm/control point frame names
    jbc = _fixed_joint_map(models_dir / "urdf" / spec["spheres_urdf"])
    base_stage, link_paths = _link_paths(base_path)
    if base_stage.GetDefaultPrim().GetName() != spec["default_prim"]:
        raise ValueError(f"{base_path}: expected default prim {spec['default_prim']}")
    # REAL rigid-body links only. `link_paths` also has an all-prim fallback, so
    # a folded task/root frame (URDFImporter 3.0 collapses empty links to
    # Xforms) appears there too -- but it is NOT a body, so bake() must not treat
    # it as "FK'd directly". Such folded frames get baked as offset frames below.
    real_bodies = {p.GetName() for p in base_stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}

    out_dir = models_dir / "USD" / spec["out_dir"]
    delta_path = out_dir / f"{name}_fabrics_delta.usda"
    base_rel = (
        Path(spec["base"]).name
        if Path(spec["base"]).parent == Path(spec["out_dir"])
        else Path("..") / spec["base"]
    )

    if delta_path.exists():
        delta_path.unlink()
    delta = Sdf.Layer.CreateNew(str(delta_path))
    delta.subLayerPaths = [str(base_rel)]
    delta.defaultPrim = spec["default_prim"]
    stage = Usd.Stage.Open(delta)
    stage.SetEditTarget(stage.GetRootLayer())

    # Bake each task frame (collision spheres AND palm/control points, treated
    # identically) as a PURE-VISUAL Xform nested under its parent -- a real link
    # OR another task frame -- preserving the chain. The Xform carries only the
    # URDF joint's local translate+rotate and a `fabrics:offsetFrame` tag; NO
    # RigidBodyAPI, MassAPI, or joints whatsoever. So PhysX never sees them (the
    # GUI articulation stays at the real-link count) and _synthesize_offset_frames
    # reconstructs each as a massless FK frame at parse time. A collision-sphere
    # frame that IS a real link (kuka's iiwa7_link_2 -- a sphere at the link
    # origin) instead gets a visual-only Sphere child under the real link (the
    # fabric FK's the link directly for collision; this is just the marker).
    baked = {}  # frame -> Sdf.Path (offset frames only)
    missing = []
    real_link_frames = []
    real_link_sphere_paths = []  # viz spheres added onto real-link sphere frames

    def _viz_sphere(sphere_path, radius):
        """Author a visible collision-sphere marker (no physics APIs)."""
        sph = UsdGeom.Sphere.Define(stage, sphere_path)
        sph.CreateRadiusAttr(float(radius))
        sph.CreateExtentAttr(
            [Gf.Vec3f(-radius, -radius, -radius), Gf.Vec3f(radius, radius, radius)]
        )
        sph.CreateDisplayColorAttr([Gf.Vec3f(*SPHERE_COLOR)])
        sph.CreateDisplayOpacityAttr([float(SPHERE_OPACITY)])
        return sph

    def bake(frame):
        if frame in baked:
            return baked[frame]
        if frame in real_bodies:
            # The frame is a real rigid-body link; the taskmap FK's it directly.
            # If it also carries a collision radius (a sphere centered at the
            # link's own origin), add a visual-only Sphere child so the marker is
            # present -- otherwise these spheres would be invisible in the viewer.
            real_link_frames.append(frame)
            radius = radii.get(frame)
            if radius is not None:
                sp = link_paths[frame].AppendChild(frame + "_fabric_sphere")
                _viz_sphere(sp, radius)
                real_link_sphere_paths.append(sp)
            return None
        if frame not in jbc:
            missing.append(frame)
            return None
        parent, xyz, rpy = jbc[frame]
        if parent in real_bodies:
            parent_path = link_paths[parent]
        else:
            parent_path = bake(parent)  # bake the chain ancestor first
            if parent_path is None:
                missing.append(frame)
                return None
        radius = radii.get(frame)
        path = parent_path.AppendChild(frame)
        if radius is not None:
            # The frame IS a visible UsdGeom.Sphere carrying its own radius. Not
            # instanced: USD scenegraph instancing renders the shared PROTOTYPE
            # (the instance's namespace children), but a lone Gprim's geometry
            # lives on the instance ROOT, so an instanceable Sphere renders an
            # empty prototype = invisible. These carry NO physics APIs, so the
            # kinematic parse drops them; _synthesize reads only translation +
            # rotation (a sphere's orientation is irrelevant), so the FK center
            # is correct. 143 procedural spheres with no physics are cheap.
            frame_prim = _viz_sphere(path, radius).GetPrim()
        else:
            # Control markers are plain Xforms (they may parent child frames and
            # carry no geometry of their own).
            frame_prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        xf = UsdGeom.Xformable(frame_prim)
        # A folded frame that already exists in the base (e.g. droid's
        # right_gripper) carries xformOps from the importer; clear the order so
        # re-authoring the offset here doesn't collide ("xformOp already exists").
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in xyz]))
        rot = _rpy_to_quatf(rpy)
        if any(abs(v) > 1e-12 for v in rpy):
            xf.AddOrientOp().Set(rot)
        frame_prim.CreateAttribute("fabrics:offsetFrame", Sdf.ValueTypeNames.Bool).Set(True)
        baked[frame] = path
        return path

    # Expand the robot_config control frames to their full fixed-joint subtree in
    # the sphere URDF: palm control-point offset frames (l_palm_ctrl_xp/xn/...)
    # are fixed-joint children of the palm control frame. Now that the base USD
    # no longer carries them as real links (stripped from the no_spheres URDF),
    # the delta bakes the WHOLE subtree as visual offset frames.
    control_all = list(control)
    seen_ctrl = set(control)
    changed = True
    while changed:
        changed = False
        for child, (parent, _cxyz, _crpy) in jbc.items():
            if parent in seen_ctrl and child not in seen_ctrl:
                seen_ctrl.add(child)
                control_all.append(child)
                changed = True

    for frame in list(radii) + control_all + list(spec.get("extra_frames", [])):
        bake(frame)

    # Control-point frames that URDFImporter kept as REAL links in the base are
    # fabric-only task frames, not dynamic links.
    # Use the declared control frames and their fixed-joint descendants, including
    # flat imported hierarchies. Names and mass thresholds cannot distinguish
    # task frames from physical links or actuated descendants.
    # Demote each to a pure-visual offset frame -- strip RigidBodyAPI/MassAPI,
    # disable the anchoring fixed joint, tag `fabrics:offsetFrame` -- so they add
    # ZERO articulation links in the GUI (identical to the collision spheres)
    # while _synthesize_offset_frames still reconstructs them for the fabric.
    # Their local prim transform (set by URDFImporter to the joint offset) is
    # exactly what the reconstruction reads.
    control_paths = {
        prim.GetPath()
        for prim in base_stage.Traverse()
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetName() in seen_ctrl
    }
    demoted = []
    for cpath in sorted(control_paths):
        op = stage.OverridePrim(cpath)
        if op.HasAPI(UsdPhysics.RigidBodyAPI):
            op.RemoveAPI(UsdPhysics.RigidBodyAPI)
            op.CreateAttribute("fabrics:offsetFrame", Sdf.ValueTypeNames.Bool).Set(True)
            demoted.append(cpath.name)
        if op.HasAPI(UsdPhysics.MassAPI):
            op.RemoveAPI(UsdPhysics.MassAPI)
    # Flat USD exports put control links beside physical bodies. Once demoted,
    # those siblings would have no kinematic parent for offset-frame parsing.
    # Re-bake them under their joint parent using the same frame-authoring path
    # as control frames that were absent from the base altogether.
    flat_controls = [
        path
        for path in sorted(control_paths)
        if base_stage.GetPrimAtPath(path).GetParent().GetName() not in real_bodies
    ]
    for path in flat_controls:
        stage.OverridePrim(path).SetActive(False)
        real_bodies.remove(path.name)
    for path in flat_controls:
        bake(path.name)
    for jp in base_stage.Traverse():
        if jp.GetTypeName() == "PhysicsFixedJoint":
            b0 = jp.GetRelationship("physics:body0").GetTargets()
            b1 = jp.GetRelationship("physics:body1").GetTargets()
            if (b0 and b0[0] in control_paths) or (b1 and b1[0] in control_paths):
                # DEACTIVATE, don't just jointEnabled=False: PhysX still *creates*
                # a disabled joint and errors on the now-degenerate body0==body1
                # (both ends resolve to the demoted frame's nearest rigid
                # ancestor). Deactivation removes the prim from the composed stage
                # so neither the GUI PhysX loader nor Newton's add_usd sees it.
                stage.OverridePrim(jp.GetPath()).SetActive(False)
    real_link_frames = [f for f in real_link_frames if f not in seen_ctrl]

    # PhysX-stability floor: a few real links carry a placeholder sub-microgram
    # mass with (near-)zero inertia straight from URDFImporter (fingertips, tool
    # tips). In an articulation that gives PhysX a
    # ~1e9-1e12 inverse mass/inertia -> NaN "Invalid PhysX transform" on play.
    # These stay REAL kinematic links (they're FK'd / structural, so we do NOT
    # demote them); we just floor mass+inertia to safe values IN THE FABRIC DELTA
    # -- the fabric drives joints kinematically so the added gram is irrelevant,
    # and the physics/RL profiles keep the original values via their own layers.
    MASS_FLOOR, INERTIA_FLOOR = 1.0e-3, 1.0e-5
    floored = []
    for p in base_stage.Traverse():
        if not p.HasAPI(UsdPhysics.RigidBodyAPI) or p.GetPath() in control_paths:
            continue
        m = UsdPhysics.MassAPI(p) if p.HasAPI(UsdPhysics.MassAPI) else None
        mass = m.GetMassAttr().Get() if m and m.GetMassAttr().HasAuthoredValue() else None
        di = (
            m.GetDiagonalInertiaAttr().Get()
            if m and m.GetDiagonalInertiaAttr().HasAuthoredValue()
            else None
        )
        tiny_mass = mass is not None and mass < 1.0e-5
        tiny_inertia = di is None or all(abs(x) < 1.0e-6 for x in di)
        if tiny_mass and tiny_inertia:
            oma = UsdPhysics.MassAPI.Apply(stage.OverridePrim(p.GetPath()))
            oma.CreateMassAttr(MASS_FLOOR)
            oma.CreateDiagonalInertiaAttr(Gf.Vec3f(INERTIA_FLOOR, INERTIA_FLOOR, INERTIA_FLOOR))
            floored.append(p.GetName())

    # Visibility toggle: a `collisionSpheres` variant set on the default prim
    # flips every visual sphere between `shown` (default) and `hidden`, so they
    # can be turned off in the GUI (a dropdown on the robot prim) without
    # regenerating. Only the Sphere geometry is toggled -- the FK offset frames
    # (which carry the tag the fabric reconstructs) stay present and visible-
    # agnostic, so toggling never affects the fabric kinematics.
    sphere_paths = [baked[f] for f in baked if radii.get(f) is not None] + real_link_sphere_paths
    if sphere_paths:
        default_prim = stage.GetPrimAtPath(Sdf.Path("/" + spec["default_prim"]))
        cvset = default_prim.GetVariantSets().AddVariantSet("collisionSpheres")
        cvset.AddVariant("shown")
        cvset.AddVariant("hidden")
        cvset.SetVariantSelection("hidden")
        with cvset.GetVariantEditContext():
            for sp in sphere_paths:
                UsdGeom.Imageable(stage.GetPrimAtPath(sp)).CreateVisibilityAttr(
                    UsdGeom.Tokens.invisible
                )
        cvset.SetVariantSelection("shown")  # default: spheres visible

    spheres_n = sum(1 for f in baked if radii.get(f) is not None)
    markers_n = sum(1 for f in baked if radii.get(f) is None)

    # Fabric home: default_config_rad as PD targets + matching initial state.
    joints = {
        p.GetName(): (
            p.GetPath(),
            "angular" if p.GetTypeName() == "PhysicsRevoluteJoint" else "linear",
        )
        for p in base_stage.Traverse()
        if p.GetTypeName() in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint")
    }
    targeted = 0
    for jname, target_rad in _fabric_home(name).items():
        if jname not in joints:
            continue
        jpath, axis = joints[jname]
        tgt = target_rad * DEG_PER_RAD if axis == "angular" else float(target_rad)
        jp = stage.OverridePrim(jpath)
        jp.CreateAttribute(f"drive:{axis}:physics:targetPosition", Sdf.ValueTypeNames.Float).Set(
            tgt
        )
        jp.CreateAttribute(f"state:{axis}:physics:position", Sdf.ValueTypeNames.Float).Set(tgt)
        jp.CreateAttribute(f"state:{axis}:physics:velocity", Sdf.ValueTypeNames.Float).Set(0.0)
        targeted += 1

    # Mimic joints (URDF <mimic>) baked as fabrics:mimic* attrs so the fabric
    # can re-bin them onto their master (USD has no native <mimic>).
    mimic_n = 0
    for jname, (master, mult, off) in _mimic_joints(models_dir / "urdf" / spec["spheres_urdf"]).items():
        if jname not in joints:
            continue
        jp = stage.OverridePrim(joints[jname][0])
        jp.CreateAttribute("fabrics:mimicMaster", Sdf.ValueTypeNames.String).Set(master)
        jp.CreateAttribute("fabrics:mimicMultiplier", Sdf.ValueTypeNames.Float).Set(float(mult))
        jp.CreateAttribute("fabrics:mimicOffset", Sdf.ValueTypeNames.Float).Set(float(off))
        mimic_n += 1

    # The relationship preserves controller sphere order independently of USD traversal.
    def sphere_path(frame: str) -> Sdf.Path:
        return (link_paths[frame].AppendChild(frame + "_fabric_sphere")
                if frame in real_bodies else baked[frame])

    targets = []
    for frame in radii:
        path = sphere_path(frame)
        stage.GetPrimAtPath(path).CreateAttribute(
            "fabrics:collisionFrame", Sdf.ValueTypeNames.Token).Set(frame)
        targets.append(path)
    stage.GetDefaultPrim().CreateRelationship("fabrics:collisionSpheres").SetTargets(targets)

    delta.subLayerPaths = []
    delta.defaultPrim = spec["default_prim"]
    # Z-up at meter scale (Isaac); an unset upAxis composes as USD-default Y-up.
    delta.pseudoRoot.SetInfo("upAxis", "Z")
    delta.pseudoRoot.SetInfo("metersPerUnit", 1.0)
    delta.Save()
    print(
        f"=== {name}: {spheres_n} visual spheres + {markers_n} control markers "
        f"+ {targeted} fabric-home PD targets + {mimic_n} mimic joints "
        f"-> {delta_path.relative_to(models_dir)}"
    )
    if demoted:
        print(
            f"    demoted {len(demoted)} base ctrl link(s) to visual offset "
            f"frames: {demoted[:8]}{' ...' if len(demoted) > 8 else ''}"
        )
    if floored:
        print(
            f"    floored mass/inertia on {len(floored)} near-massless real "
            f"link(s) for PhysX stability: {floored[:8]}"
            f"{' ...' if len(floored) > 8 else ''}"
        )
    if real_link_frames:
        print(
            f"    {len(real_link_frames)} frame(s) are real links (FK'd "
            f"directly, {len(real_link_sphere_paths)} got a collision-sphere "
            f"marker): {real_link_frames[:6]}"
        )
    if missing:
        print(f"    WARNING unmatched: {missing[:8]}{' ...' if len(missing) > 8 else ''}")
    return delta_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=writable_models_directory, required=True)
    models_dir = parser.parse_args().models_dir
    for name, spec in SPECS.items():
        build_robot(name, spec, models_dir)


if __name__ == "__main__":
    main()
