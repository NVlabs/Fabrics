"""Convert a URDF to USD headlessly using Isaac Sim's URDF importer.

Usage:
    OMNI_KIT_ACCEPT_EULA=YES conda run -n isaaclab_v3 python scripts/urdf_to_usd.py \
        --models-dir "$MODELS_DIR" \
        --urdf $MODELS_DIR/urdf/franka/franka.urdf \
        --usd  $MODELS_DIR/USD/franka_sim/franka_sim.usd \
        [--merge_fixed_joints]      # default: keep fixed joints separate
        [--no-fixed_base]           # default base variant: --fixed_base

The asset is always imported free-floating and exported with a `baseFixture`
variant set holding a `fixed` and a `floating` variant. `floating` keeps
ArticulationRootAPI on the base link (free base). `fixed` adds a world-anchored
PhysicsFixedJoint and pins the base link to the world. By default the pinned
link keeps ArticulationRootAPI and the world joint is only the pin; `--fixed_root_mode
joint` is retained only as a legacy escape hatch. Switch variants with the simulation STOPPED (the
per-variant articulation is rebuilt on the next play). `--fixed_base` /
`--no-fixed_base` only picks which variant is selected by default; consumers
(and the collision-sphere / camera delta layers that sublayer on top) can select
either variant.

After conversion, visually inspect robot USD changes in Isaac Sim before
committing the regenerated asset:
    <isaac-sim>/isaac-sim.sh <path-to-generated.usd>

Prints the warning log and a summary of prims created so we can diff between
URDF variants without having to launch the GUI.
"""
import argparse
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fabrics_sim.utils.path_utils import writable_models_directory

if TYPE_CHECKING:
    from pxr import Usd

_DEG_PER_RAD = 180.0 / math.pi


def apply_urdf_mass_properties(stage: "Usd.Stage", urdf_path: str) -> int:
    """Restate every rigid body's mass and inertia from the URDF.

    The Isaac >= 6.0 importer diagonalizes inertia to principal axes and stores
    the conjugate of the rotation PhysX loads, which keeps the principal values
    intact while loading a genuinely different tensor -- 24 of this arm's 50
    bodies, up to 2e-2 absolute on values of order 1e-2. The pre-6.0 importer
    honoured the URDF tensor exactly (``import_inertia_tensor``, an option the
    6.0 config no longer exposes), so without this the conversion silently
    regresses every robot's dynamics.

    Args:
        stage: Stage to author onto, typically the flattened import result.
        urdf_path: URDF the stage was converted from.

    Returns:
        Number of bodies whose mass properties were restated.
    """
    from pxr import Gf, UsdPhysics
    from urdf_mass_props import load_urdf_mass_properties, principal_axes_form

    props = load_urdf_mass_properties(urdf_path)
    restated = 0
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.GetName() not in props:
            continue
        link = props[prim.GetName()]
        diagonal, quaternion = principal_axes_form(link)
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr(link.mass)
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*diagonal))
        mass_api.CreatePrincipalAxesAttr(
            Gf.Quatf(quaternion[0], Gf.Vec3f(quaternion[1], quaternion[2], quaternion[3]))
        )
        restated += 1
    return restated


def apply_urdf_drive_gains(stage: "Usd.Stage", urdf_path: str) -> int:
    """Author per-joint PD gains from the URDF's ``<dynamics>`` onto USD drives.

    The importer reads ``<dynamics damping>`` but authors it in the URDF's
    rad-native units, while the stage it writes is degree-native for angular
    quantities (it converts joint limits) -- so an angular damping arrives
    57.3x too large. It reads no URDF tag at all for drive stiffness, leaving
    it at zero. Robots needing real gains therefore carry kp in a non-standard
    ``stiffness`` attribute on ``<dynamics>`` and both gains are authored here,
    converted to per-degree for angular drives.

    ``drive:*:physics:type`` is authored as ``force`` rather than left to the
    schema fallback: an ``acceleration`` drive scales torque by joint inertia,
    which collapses effective stiffness on light links and causes finger/wrist
    drift.

    Args:
        stage: Stage to author onto, typically the flattened import result.
        urdf_path: URDF the stage was converted from.

    Returns:
        Number of joints whose gains were authored.

    Raises:
        RuntimeError: A URDF joint declaring gains has no matching USD joint
            prim, meaning the conversion dropped it and the gains would
            silently never apply.
    """
    # Imported here, not at module scope: Kit must boot before any USD library
    # loads, so main() cannot afford a pxr import at import time.
    from pxr import UsdPhysics

    gains: dict[str, tuple[float, float]] = {}
    for joint in ET.parse(urdf_path).getroot().findall("joint"):
        dynamics = joint.find("dynamics")
        if dynamics is None:
            continue
        kp, kv = dynamics.get("stiffness"), dynamics.get("damping")
        if kp is None or kv is None:
            continue
        gains[joint.attrib["name"]] = (float(kp), float(kv))
    if not gains:
        return 0

    joint_prims = {}
    for prim in stage.Traverse():
        if prim.GetTypeName() in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint"):
            joint_prims[prim.GetName()] = prim

    for name, (kp, kv) in gains.items():
        if name not in joint_prims:
            raise RuntimeError(
                f"joint {name}: declares <dynamics> gains but the conversion "
                "produced no matching USD joint prim; the gains would not apply"
            )
        prim = joint_prims[name]
        if prim.GetTypeName() == "PhysicsRevoluteJoint":
            axis, kp_usd, kv_usd = "angular", kp / _DEG_PER_RAD, kv / _DEG_PER_RAD
        else:
            axis, kp_usd, kv_usd = "linear", kp, kv
        drive = UsdPhysics.DriveAPI.Apply(prim, axis)
        drive.CreateStiffnessAttr(kp_usd)
        drive.CreateDampingAttr(kv_usd)
        drive.CreateTypeAttr("force")
    return len(gains)


def _load_autogen_config(robot_name, models_dir: Path):
    """Load per-robot URDF->USD parameters from robot_autogen.yaml.

    Returns the robot's entry with ``urdf``/``usd`` resolved to absolute paths.
    Raises loudly on an unknown robot or a missing required key so a typo or a
    half-authored entry fails before the importer runs with wrong defaults.

    Args:
        robot_name: key into robot_autogen.yaml.

    Returns:
        dict of autogen parameters (absolute urdf/usd plus any importer flags).
    """
    import yaml

    cfg_path = Path(__file__).with_name("robot_autogen.yaml")
    with open(cfg_path, encoding="utf-8") as f:
        all_cfg = yaml.safe_load(f)
    if robot_name not in all_cfg:
        raise SystemExit(
            f"--robot {robot_name!r} not in {cfg_path}; "
            f"known robots: {sorted(all_cfg)}")
    entry = dict(all_cfg[robot_name])
    for key in ("urdf", "usd"):
        if key not in entry:
            raise SystemExit(
                f"{cfg_path}: robot {robot_name!r} missing required '{key}'")
        entry[key] = str((models_dir / entry[key]).resolve())
    return entry


_DEFAULT_MISSING_INERTIAL_MASS = 1.0
_DEFAULT_MISSING_INERTIAL_MATRIX = np.eye(3)
_MIN_PHYSX_MASS = 1.0e-8
_MIN_PHYSX_DIAGONAL_INERTIA = 1.0e-4


def _parse_vec(text, default):
    if text is None:
        return tuple(default)
    values = tuple(float(v) for v in text.split())
    if len(values) != len(default):
        raise ValueError(f"Expected {len(default)} values, got {len(values)}: {text!r}")
    return values


def _rpy_matrix(rpy):
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _quat_from_matrix(matrix):
    """Return a normalized (w, x, y, z) quaternion from a rotation matrix."""
    matrix = np.asarray(matrix, dtype=float)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (matrix[2, 1] - matrix[1, 2]) / s
        y = (matrix[0, 2] - matrix[2, 0]) / s
        z = (matrix[1, 0] - matrix[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(matrix)))
        if i == 0:
            s = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            w = (matrix[2, 1] - matrix[1, 2]) / s
            x = 0.25 * s
            y = (matrix[0, 1] + matrix[1, 0]) / s
            z = (matrix[0, 2] + matrix[2, 0]) / s
        elif i == 1:
            s = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            w = (matrix[0, 2] - matrix[2, 0]) / s
            x = (matrix[0, 1] + matrix[1, 0]) / s
            y = 0.25 * s
            z = (matrix[1, 2] + matrix[2, 1]) / s
        else:
            s = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            w = (matrix[1, 0] - matrix[0, 1]) / s
            x = (matrix[0, 2] + matrix[2, 0]) / s
            y = (matrix[1, 2] + matrix[2, 1]) / s
            z = 0.25 * s

    quat = np.array([w, x, y, z], dtype=float)
    norm = np.linalg.norm(quat)
    if not np.isfinite(norm) or norm <= 0.0:
        return (1.0, 0.0, 0.0, 0.0)
    quat /= norm
    if quat[0] < 0.0:
        quat *= -1.0
    return tuple(float(v) for v in quat)


def _matrix_from_quat(quat):
    w, x, y, z = quat
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z),
             2.0 * (x * y - z * w),
             2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w),
             1.0 - 2.0 * (x * x + z * z),
             2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w),
             2.0 * (y * z + x * w),
             1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _link_frame_inertia(inertia, inertial_rpy):
    inertia = np.asarray(inertia, dtype=float)
    inertia = 0.5 * (inertia + inertia.T)
    # URDF inertia is expressed in the inertial frame. Rotate it into the link
    # frame before writing USD attributes.
    rotation = _rpy_matrix(inertial_rpy)
    inertia_link = rotation @ inertia @ rotation.T
    return 0.5 * (inertia_link + inertia_link.T)


def _principal_inertia(inertia_link):
    """Convert a link-frame inertia matrix to USD principal axes."""
    inertia_link = np.asarray(inertia_link, dtype=float)

    diagonal, axes = np.linalg.eigh(inertia_link)
    diagonal = np.where(
        np.logical_and(diagonal < 0.0, diagonal > -1.0e-12),
        0.0,
        diagonal,
    )
    if np.any(diagonal < 0.0):
        raise ValueError(
            "Inertia tensor is not positive semidefinite: "
            f"{inertia_link}")
    if np.linalg.det(axes) < 0.0:
        axes[:, 0] *= -1.0
    return tuple(float(v) for v in diagonal), _quat_from_matrix(axes)


def _read_urdf_inertials(urdf_path):
    inertials = {}
    root = ET.parse(urdf_path).getroot()
    child_links = {
        joint.find("child").get("link")
        for joint in root.findall("joint")
        if joint.find("child") is not None
    }
    root_links = {
        link.get("name")
        for link in root.findall("link")
        if link.get("name") not in child_links
    }

    for link in root.findall("link"):
        name = link.get("name")
        inertial = link.find("inertial")
        if name is None:
            continue

        if inertial is None:
            if name in root_links:
                continue
            # Match Newton's current URDF importer fallback for non-root links
            # without an <inertial> block.
            inertials[name] = {
                "mass": _DEFAULT_MISSING_INERTIAL_MASS,
                "center_of_mass": (0.0, 0.0, 0.0),
                "inertia": _DEFAULT_MISSING_INERTIAL_MATRIX,
                "diagonal_inertia": (1.0, 1.0, 1.0),
                "principal_axes": (1.0, 0.0, 0.0, 0.0),
            }
            continue

        mass_el = inertial.find("mass")
        inertia_el = inertial.find("inertia")
        if mass_el is None or inertia_el is None:
            continue

        origin_el = inertial.find("origin")
        xyz = _parse_vec(
            origin_el.get("xyz") if origin_el is not None else None,
            (0.0, 0.0, 0.0),
        )
        rpy = _parse_vec(
            origin_el.get("rpy") if origin_el is not None else None,
            (0.0, 0.0, 0.0),
        )
        inertia = np.array(
            [
                [
                    float(inertia_el.get("ixx", "0.0")),
                    float(inertia_el.get("ixy", "0.0")),
                    float(inertia_el.get("ixz", "0.0")),
                ],
                [
                    float(inertia_el.get("ixy", "0.0")),
                    float(inertia_el.get("iyy", "0.0")),
                    float(inertia_el.get("iyz", "0.0")),
                ],
                [
                    float(inertia_el.get("ixz", "0.0")),
                    float(inertia_el.get("iyz", "0.0")),
                    float(inertia_el.get("izz", "0.0")),
                ],
            ],
            dtype=float,
        )
        inertia_link = _link_frame_inertia(inertia, rpy)
        diagonal, principal_axes = _principal_inertia(inertia_link)
        inertials[name] = {
            "mass": float(mass_el.get("value", "0.0")),
            "center_of_mass": xyz,
            "inertia": inertia_link,
            "diagonal_inertia": diagonal,
            "principal_axes": principal_axes,
        }
    return inertials


def _physx_safe_inertial(inertial):
    """Return mass properties that are valid for PhysX articulation playback.

    Several helper links intentionally carry zero URDF mass/inertia. PhysX
    warns and may destabilize or crash when asked to simulate rigid bodies with
    non-positive mass properties. Keep the authored USD mass properties tiny
    but positive so every USD consumer sees the same values.
    """
    mass = float(inertial["mass"])
    diagonal = tuple(float(v) for v in inertial["diagonal_inertia"])
    if not np.isfinite(mass) or mass <= 0.0:
        mass = _MIN_PHYSX_MASS
    safe_diagonal = tuple(
        v if np.isfinite(v) and v > 0.0 else _MIN_PHYSX_DIAGONAL_INERTIA
        for v in diagonal
    )
    safe = dict(inertial)
    safe["mass"] = mass
    safe["diagonal_inertia"] = safe_diagonal
    if safe_diagonal != diagonal:
        rotation = _matrix_from_quat(inertial["principal_axes"])
        safe["inertia"] = rotation @ np.diag(safe_diagonal) @ rotation.T
    return safe


def _canonicalize_default_prim(usd_path, default_prim_name):
    from pxr import Sdf, Usd

    if not Sdf.Path.IsValidIdentifier(default_prim_name):
        raise ValueError(f"invalid default prim name: {default_prim_name!r}")
    layer = Sdf.Layer.FindOrOpen(usd_path)
    if layer is None:
        raise RuntimeError(f"failed to open USD layer: {usd_path}")
    old_name = layer.defaultPrim
    if not old_name or old_name == default_prim_name:
        return
    old_path = Sdf.Path.absoluteRootPath.AppendChild(old_name)
    new_path = Sdf.Path.absoluteRootPath.AppendChild(default_prim_name)
    if layer.GetPrimAtPath(new_path):
        raise RuntimeError(f"cannot rename {old_path} to existing {new_path}")
    edit = Sdf.BatchNamespaceEdit()
    edit.Add(Sdf.NamespaceEdit.Rename(old_path, default_prim_name))
    can_apply = layer.CanApply(edit)
    ok = can_apply[0] if isinstance(can_apply, tuple) else bool(can_apply)
    if not ok:
        raise RuntimeError(f"cannot rename default prim {old_path}: {can_apply}")
    layer.Apply(edit)
    layer.defaultPrim = default_prim_name
    layer.Save()
    stage = Usd.Stage.Open(usd_path)
    root = stage.GetDefaultPrim()
    if root:
        variant_sets = root.GetVariantSets()
        for vset_name in variant_sets.GetNames():
            vset = variant_sets.GetVariantSet(vset_name)
            selected = vset.GetVariantSelection()
            for variant in vset.GetVariantNames():
                vset.SetVariantSelection(variant)
                with vset.GetVariantEditContext():
                    for prim in stage.Traverse():
                        for rel in prim.GetRelationships():
                            targets = rel.GetTargets()
                            if not targets:
                                continue
                            rewritten = []
                            changed = False
                            for target in targets:
                                target_text = str(target)
                                old_text = str(old_path)
                                if target == old_path:
                                    target = new_path
                                    changed = True
                                elif target_text.startswith(old_text + "/"):
                                    target = new_path.AppendPath(
                                        target.MakeRelativePath(old_path))
                                    changed = True
                                rewritten.append(target)
                            if changed:
                                rel.SetTargets(rewritten)
            if selected:
                vset.SetVariantSelection(selected)
        stage.GetRootLayer().Save()
    print(f"    renamed defaultPrim {old_name} -> {default_prim_name}")


def deactivate_bodyless_joints(usd_path):
    """Deactivate joints whose body targets do not resolve to a prim.

    The folded-frame re-materialization can leave frame joints whose body
    relationships still carry the importer's original default-prim name;
    default-prim canonicalization renames the prim tree but not these targets, so
    the joint resolves to no bodies and PhysX logs "CreateJoint - no bodies
    defined". Such a joint is inert (its frame is positioned by its own xform), so
    deactivate it in the base -- every profile that sublayers the base then
    composes it inactive too. A joint whose body0 is the world (no target) is left
    alone; only unresolvable AUTHORED targets trigger deactivation.
    """
    from pxr import Usd

    stage = Usd.Stage.Open(usd_path)
    deactivated = []
    for prim in stage.Traverse():
        if "Joint" not in prim.GetTypeName():
            continue
        unresolved = False
        for rel_name in ("physics:body0", "physics:body1"):
            rel = prim.GetRelationship(rel_name)
            for target in (rel.GetTargets() if rel else []):
                if not stage.GetPrimAtPath(target).IsValid():
                    unresolved = True
        if unresolved:
            prim.SetActive(False)
            deactivated.append(prim.GetPath().pathString)
    if deactivated:
        stage.GetRootLayer().Save()
        print(f"    deactivated {len(deactivated)} joint(s) with unresolvable "
              f"bodies: {deactivated}")


def apply_urdf_inertials_to_stage(stage, urdf_path):
    """Author URDF link inertials onto matching USD rigid-body prims."""
    from pxr import Gf, Sdf, UsdPhysics

    inertials = _read_urdf_inertials(urdf_path)
    rigid_prim_by_name = {
        prim.GetName(): prim
        for prim in stage.Traverse()
        if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    }

    patched = 0
    skipped = []
    for link_name, inertial in inertials.items():
        prim = rigid_prim_by_name.get(link_name)
        if prim is None:
            skipped.append(link_name)
            continue

        mass_api = UsdPhysics.MassAPI.Apply(prim)
        physics_inertial = _physx_safe_inertial(inertial)
        if prim.HasAttribute("physics:density"):
            prim.RemoveProperty("physics:density")
        mass_api.CreateMassAttr(float(physics_inertial["mass"]))
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*physics_inertial["center_of_mass"]))
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*physics_inertial["diagonal_inertia"]))
        mass_api.CreatePrincipalAxesAttr(Gf.Quatf(*physics_inertial["principal_axes"]))
        for row_index, row in enumerate(physics_inertial["inertia"]):
            prim.CreateAttribute(
                f"fabrics:inertiaRow{row_index}",
                Sdf.ValueTypeNames.Double3,
                custom=True,
            ).Set(Gf.Vec3d(*[float(v) for v in row]))
        patched += 1
    return patched, skipped


def author_base_fixture_variants(stage, default_fixed_base, fixed_anchor_link=None,
                                 fixed_root_mode="link"):
    """Add a `baseFixture` variant set with `fixed` and `floating` variants.

    `fixed_anchor_link` (optional): the NAME of the link the `fixed` variant pins
    to the world. Defaults to the kinematic tree root. Override it for robots
    whose tree root sits below joints that should not be free in a fixed-base
    demo -- e.g. a mobile base whose root `base_link` is below
    prismatic X/Y slide joints, so pinning `base_link` leaves the chassis (and
    the whole robot) free to slide/sway. Pinning a higher link (e.g. the chassis)
    re-roots the fixed articulation there, planting the visible robot firmly.

    The stage is imported free-floating, so the importer applies
    ArticulationRootAPI to the base link. We move that API per variant so PhysX
    builds the canonical articulation in each case:

      * `floating` -> ArticulationRootAPI stays on the base link, no world
        joint: a floating-base articulation.
      * `fixed` -> authors a world-anchored PhysicsFixedJoint (body0 = world,
        body1 = the fixed anchor link). By default, ArticulationRootAPI stays on
        the pinned anchor link and the world joint is just the pin. The legacy
        ``fixed_root_mode="joint"`` keeps ArticulationRootAPI on the joint.

    A real fixed joint is used rather than `physxArticulation:fixBase`: that
    attribute is absent in Isaac 6.0's PhysX schema. Link-root mode keeps both
    variants rooted on the same link while the fixed variant adds the world pin.
    Switch the variant with the simulation STOPPED so PhysX cooks the per-variant
    articulation fresh on the next play.

    Returns the path string of the base link.
    """
    from pxr import Gf, UsdGeom, UsdPhysics

    if fixed_root_mode not in ("joint", "link"):
        raise ValueError(
            f"fixed_root_mode must be 'joint' or 'link', got {fixed_root_mode!r}"
        )

    roots = [p for p in stage.Traverse()
             if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if not roots:
        raise RuntimeError(
            "no ArticulationRootAPI prim found; cannot author base-fixture "
            "variants")
    for r in roots:
        if r.GetTypeName() in ("PhysicsFixedJoint", "PhysicsRevoluteJoint",
                               "PhysicsPrismaticJoint"):
            raise RuntimeError(
                f"articulation root landed on a joint prim {r.GetPath()}; "
                "the import must be free-floating so the root is on the base "
                "link")

    # Pick the TRUE kinematic tree root: the rigid body that is not the child
    # (body1) of any joint. `roots[0]` is NOT safe -- Isaac's URDFImporter can
    # apply ArticulationRootAPI to more than one link (a split mobile base gets
    # it on both a stray planar-chain link and the real chassis root), and
    # traversal order then decides which one
    # wins. Pinning the wrong link (a leaf disconnected from the tree in the
    # mobile-base variant) leaves the real root floating and the robot falls.
    joint_types = ("PhysicsFixedJoint", "PhysicsRevoluteJoint",
                   "PhysicsPrismaticJoint")
    rigid_bodies = [p for p in stage.Traverse()
                    if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    default_prim_path = stage.GetDefaultPrim().GetPath()
    joint_children = set()
    for p in stage.Traverse():
        if p.GetTypeName() not in joint_types:
            continue
        # A joint whose parent (body0) is the world / robot default prim rather
        # than a link is a BASE ANCHOR -- its child IS the kinematic tree root,
        # not a non-root link. That is how the importer wires a mobile base:
        # its first planar joint has body0=the default prim (a URDF `base_link`
        # without <inertial> is not a rigid body), making that joint's child the
        # tree root. Every other joint (body0 = a link -- a rigid body OR a
        # massless mount/flange link that fragments the rigid-body chain) makes
        # its child a non-root link.
        b0 = p.GetRelationship("physics:body0")
        parents = b0.GetTargets() if b0 else []
        if not parents or parents[0] == default_prim_path:
            continue
        b1 = p.GetRelationship("physics:body1")
        for t in (b1.GetTargets() if b1 else []):
            joint_children.add(t)
    tree_roots = [p for p in rigid_bodies
                  if p.GetPath() not in joint_children]
    if len(tree_roots) != 1:
        raise RuntimeError(
            "expected exactly one kinematic tree root (a rigid body that is not "
            f"any joint's child), found {[r.GetPath().pathString for r in tree_roots]}; "
            "cannot author a fixed base that reliably pins the articulation")
    base_link = tree_roots[0]
    if not base_link.HasAPI(UsdPhysics.ArticulationRootAPI):
        print(f"    NOTE: tree root {base_link.GetPath()} lacked "
              "ArticulationRootAPI from the importer; authoring it explicitly")

    # The `fixed` variant pins the anchor link -- the tree root by default, or a
    # caller-specified link (for mobile bases whose root sits below joints that
    # must not be free when fixed).
    anchor_link = base_link
    if fixed_anchor_link:
        matches = [p for p in rigid_bodies if p.GetName() == fixed_anchor_link]
        if not matches:
            raise RuntimeError(
                f"--fixed_anchor_link {fixed_anchor_link!r} matched no rigid-body "
                f"link; available: {sorted(p.GetName() for p in rigid_bodies)[:20]}")
        anchor_link = matches[0]
        print(f"    fixed-base anchor overridden to {anchor_link.GetPath()} "
              f"(tree root is {base_link.GetPath()})")

    # World transform of the ANCHOR link so the pin matches its current pose
    # (identity for a root at the robot origin; a real offset for a higher link).
    xform = UsdGeom.XformCache().GetLocalToWorldTransform(anchor_link)
    translate = xform.ExtractTranslation()
    rotate = xform.ExtractRotationQuat().GetNormalized()
    local_rot0 = Gf.Quatf(float(rotate.GetReal()),
                          *[float(v) for v in rotate.GetImaginary()])

    default_prim = stage.GetDefaultPrim()
    joint_path = default_prim.GetPath().AppendChild("base_fixture_world_joint")

    # The importer applies ArticulationRootAPI to the base link inside a PAYLOAD
    # sub-layer (URDFImporter 3.0 packages geometry/physics as payloads), so we
    # can NOT strip it by rewriting the root layer: a local prepend won't delete
    # a payload opinion under LIVRPS. Instead we suppress it PER-VARIANT. The
    # `fixed` variant authors a variant-scoped RemoveAPI -- a `deleted` op that,
    # being a variant opinion (variants outrank references/payloads under
    # LIVRPS), removes the payload's link root, but ONLY when `fixed` is the
    # selected variant. `floating` leaves the payload's link root untouched, so
    # exactly one articulation root exists in each variant.
    vset = default_prim.GetVariantSets().AddVariantSet("baseFixture")

    # `floating`: exactly one articulation root, on the true tree root link, no
    # world joint. Strip any stray roots the importer left on other links so a
    # single unambiguous root remains.
    vset.AddVariant("floating")
    vset.SetVariantSelection("floating")
    with vset.GetVariantEditContext():
        for r in rigid_bodies:
            if r.GetPath() != base_link.GetPath():
                r.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                r.RemoveAppliedSchema("NewtonArticulationRootAPI")
        UsdPhysics.ArticulationRootAPI.Apply(base_link)

    # `fixed`: add a world FixedJoint that pins the anchor link. The root can be
    # either the joint (legacy/default) or the pinned link (Isaac 6.0).
    # Stripping only `base_link` is not enough in either mode: a residual root
    # left on another link can keep that sub-tree free-floating.
    vset.AddVariant("fixed")
    vset.SetVariantSelection("fixed")
    with vset.GetVariantEditContext():
        for r in rigid_bodies:
            if fixed_root_mode == "link" and r.GetPath() == anchor_link.GetPath():
                UsdPhysics.ArticulationRootAPI.Apply(r)
            else:
                r.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                # Newton's derived schema re-applies the base API when loaded.
                # Remove its token even when the plugin is not registered yet.
                r.RemoveAppliedSchema("NewtonArticulationRootAPI")
        joint = UsdPhysics.FixedJoint.Define(stage, joint_path)
        joint.CreateBody1Rel().SetTargets([anchor_link.GetPath()])  # body0 = world
        joint.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in translate]))
        joint.CreateLocalRot0Attr(local_rot0)
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateJointEnabledAttr(True)
        joint.CreateBreakForceAttr(3.4028235e38)
        joint.CreateBreakTorqueAttr(3.4028235e38)
        if fixed_root_mode == "joint":
            UsdPhysics.ArticulationRootAPI.Apply(joint.GetPrim())
        else:
            joint.GetPrim().RemoveAPI(UsdPhysics.ArticulationRootAPI)

    default_variant = "fixed" if default_fixed_base else "floating"
    vset.SetVariantSelection(default_variant)
    fixed_root = joint_path if fixed_root_mode == "joint" else anchor_link.GetPath()
    print(f"    authored baseFixture variant set on {default_prim.GetPath()} "
          f"(floating root={base_link.GetPath()}, fixed root={fixed_root} "
          f"[mode={fixed_root_mode}], default={default_variant})")
    return base_link.GetPath().pathString


def remove_physics_scene(stage):
    """Remove the importer's `/physicsScene` so the asset carries no scene.

    The URDF importer always writes a `UsdPhysics.Scene` prim. Baked into a
    referenceable robot asset it collides with the consuming stage's own scene
    (duplicate gravity / solver settings); the sim that loads the robot owns the
    scene. Stripping it keeps the asset a pure robot definition.
    """
    from pxr import UsdPhysics
    removed = []
    for prim in list(stage.Traverse()):
        if prim.GetTypeName() == "PhysicsScene" or prim.IsA(UsdPhysics.Scene):
            removed.append(prim.GetPath().pathString)
            stage.RemovePrim(prim.GetPath())
    if removed:
        print(f"    removed PhysicsScene prims: {removed}")
    return removed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models-dir", type=writable_models_directory, required=True)
    p.add_argument("--robot", default=None,
                   help="Robot name; loads urdf/usd and importer flags from "
                        "robot_autogen.yaml. Explicit flags below override it.")
    p.add_argument("--urdf", default=None,
                   help="Input URDF path (overrides --robot's urdf).")
    p.add_argument("--usd", default=None,
                   help="Output USD path (overrides --robot's usd).")
    p.add_argument("--merge_fixed_joints", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="Set import_config.merge_fixed_joints (default False).")
    p.add_argument("--fixed_base", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="Default base-fixture variant baked into the asset "
                        "(--fixed_base / --no-fixed_base). Both 'fixed' and "
                        "'floating' variants are always authored; this only "
                        "chooses which one is selected by default. Default: "
                        "fixed.")
    p.add_argument("--no_fix_base", dest="fixed_base", action="store_false",
                   default=None, help="Alias for --no-fixed_base.")
    p.add_argument("--fixed_anchor_link", default=None,
                   help="Name of the link the 'fixed' variant pins to the world. "
                        "Defaults to the kinematic tree root. Override for mobile "
                        "bases whose root sits below joints that must not be free "
                        "when fixed (e.g. a chassis above an X/Y slide).")
    p.add_argument("--fixed_root_mode", choices=("joint", "link"), default=None,
                   help="Where the fixed variant authors ArticulationRootAPI. "
                        "'link' (default) keeps the root on the pinned anchor "
                        "link and uses the world joint only as a pin. 'joint' "
                        "keeps the world-FixedJoint root.")
    p.add_argument("--distance_scale", type=float, default=None)
    args = p.parse_args()

    # Per-robot autogen config supplies urdf/usd + importer flags; explicit CLI
    # flags override it. Without --robot the CLI must provide --urdf/--usd.
    config = _load_autogen_config(args.robot, args.models_dir) if args.robot else {}

    def _resolve(name, default):
        value = getattr(args, name)
        return value if value is not None else config.get(name, default)

    urdf = args.urdf or config.get("urdf")
    usd = args.usd or config.get("usd")
    if not urdf or not usd:
        sys.exit("provide --urdf and --usd, or --robot with them in "
                 "robot_autogen.yaml")
    merge_fixed_joints = _resolve("merge_fixed_joints", False)
    fixed_base = _resolve("fixed_base", True)
    fixed_anchor_link = _resolve("fixed_anchor_link", None)
    fixed_root_mode = _resolve("fixed_root_mode", "link")

    urdf_path = os.path.abspath(urdf)
    usd_path  = os.path.abspath(usd)
    if not os.path.exists(urdf_path):
        sys.exit(f"URDF not found: {urdf_path}")
    os.makedirs(os.path.dirname(usd_path), exist_ok=True)

    # Boot Kit FIRST (before any pxr/omni imports)
    from isaacsim import SimulationApp
    sim_app = SimulationApp({"headless": True})
    succeeded = False

    try:
        sys.stdout.reconfigure(line_buffering=True)
        # Import via the URDF importer 3.0 (`isaacsim.asset.importer.urdf`),
        # driven exactly like IsaacLab's UrdfConverter
        # (source/isaaclab/isaaclab/sim/converters/urdf_converter.py). This runs
        # the urdf-usd-converter library + the asset-transformer profile and
        # emits a STRUCTURED, INSTANCEABLE USD package (a directory:
        # <robot>/<robot>.usda + referenced geometry sub-files with shared
        # prototypes). We KEEP that instancing for batched-RL memory/perf — the
        # old omni.kit.commands path used to disable it (SetInstanceable(False)
        # + flatten) to dodge a "Show Colliders" viewport cosmetic; headless/RL
        # never hits that, so instancing wins.
        #
        # The importer also handles joint drives, self-collision, the robot
        # schema, collisions and the URDF→PhysX joint conversion internally, so
        # the old manual collision-API-move + instanceable-disable/flatten are
        # gone. We import free-floating (fix_base=False) so the articulation
        # root lands on the base link; the structural `fixed`/`floating`
        # baseFixture variant is authored on top afterwards.
        import omni.kit.app
        import omni.kit.commands
        import omni.usd
        from pxr import Usd, UsdGeom
        _mgr = omni.kit.app.get_app().get_extension_manager()
        if not _mgr.is_extension_enabled("isaacsim.asset.importer.urdf"):
            _mgr.set_extension_enabled_immediate(
                "isaacsim.asset.importer.urdf", True)
        import glob
        import shutil
        import tempfile

        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

        staging_dir = tempfile.mkdtemp(prefix="urdf_to_usd_")
        import_config = URDFImporterConfig(
            urdf_path=urdf_path,
            usd_path=staging_dir,
            merge_fixed_joints=merge_fixed_joints,
            fix_base=False,
            collision_type="Convex Hull",
            allow_self_collision=False,
            joint_drive_type="force",
            joint_target_type="position",
            run_asset_transformer=True,
            run_multi_physics_conversion=True,
        )
        print(f"--- importing {urdf_path} via URDFImporter 3.0")
        print(f"    merge_fixed_joints={import_config.merge_fixed_joints}, "
              f"fix_base={import_config.fix_base} (free-floating import; "
              f"instanceable package; default baseFixture variant="
              f"{'fixed' if fixed_base else 'floating'})")
        generated_usd_path = URDFImporter(import_config).import_urdf()
        print(f"    importer wrote package: {generated_usd_path}")

        # Open the package main stage WITHOUT flattening so the instanceable
        # geometry references survive. Downstream steps (PD gains, inertials,
        # baseFixture variant, physics-scene removal) author overrides on this
        # stage's root layer, which composes the shared geometry prototypes.
        flat_stage = Usd.Stage.Open(generated_usd_path)
        if not flat_stage:
            sys.exit(f"failed to open imported package: {generated_usd_path}")
        # Importer 3.0 can export the Physics variants without selecting one.
        # Select the intended payload before inspecting or authoring physics.
        physics = flat_stage.GetDefaultPrim().GetVariantSets().GetVariantSet("Physics")
        if "physx" not in physics.GetVariantNames():
            raise RuntimeError("imported USD has no Physics=physx payload")
        physics.SetVariantSelection("physx")

        # NOTE: the URDF importer 3.0 pipeline (create_robot_schema +
        # convert_joints_attributes + the asset-transformer profile) already
        # places PhysicsCollisionAPI/MeshCollisionAPI on the correct Mesh prims
        # and produces the instanceable geometry package, so the old manual
        # collision-API-move and the instanceable-disable/flatten/prototype-
        # delete steps are no longer needed here.

        patched = apply_urdf_drive_gains(flat_stage, urdf_path)
        print(f"    authored PD gains on {patched} joint(s) from URDF <dynamics>")

        patched_inertials, skipped_inertials = apply_urdf_inertials_to_stage(
            flat_stage, urdf_path)
        print(f"    patched URDF inertials onto {patched_inertials} rigid "
              f"body prims")
        if skipped_inertials:
            print("    skipped inertials with no matching USD rigid body: "
                  f"{', '.join(skipped_inertials[:20])}"
                  f"{' ...' if len(skipped_inertials) > 20 else ''}")

        # Re-materialize a mobile base's folded root link. The URDFImporter
        # collapses a massless root link (a `base_link` with no <inertial>)
        # into the robot prim, so a base joint's body0 becomes the DEFAULT PRIM
        # rather than a link. warp.sim.parse_usd cannot resolve a joint whose
        # parent is not a rigid body, so it silently drops that joint and the
        # mobile-base DOF vanish (the fabric cspace then mismatches the config,
        # and warp can crash). For each joint anchored to the default prim,
        # re-materialize its child's parent prim (the folded link) as a
        # tiny-mass rigid body and rewire the joint's body0 to it, restoring the
        # URDF `base_link -> ...` chain so the full mobile base
        # parses.
        from pxr import Gf as _Gf
        from pxr import UsdPhysics as _UsdPhysics
        _dp_path = flat_stage.GetDefaultPrim().GetPath()
        _scope_names = {"Geometry", "Physics", "Materials", "VisualMaterials"}
        _jtypes = ("PhysicsFixedJoint", "PhysicsRevoluteJoint",
                   "PhysicsPrismaticJoint")
        for _j in list(flat_stage.Traverse()):
            if _j.GetTypeName() not in _jtypes:
                continue
            _b0 = _j.GetRelationship("physics:body0")
            _pt = _b0.GetTargets() if _b0 else []
            if not _pt or _pt[0] != _dp_path:
                continue
            _b1 = _j.GetRelationship("physics:body1")
            _ct = _b1.GetTargets() if _b1 else []
            if not _ct:
                continue
            _child = flat_stage.GetPrimAtPath(_ct[0])
            _link = _child.GetParent() if _child and _child.IsValid() else None
            if (not _link or not _link.IsValid()
                    or _link.GetPath() == _dp_path
                    or _link.GetName() in _scope_names):
                continue
            if not _link.HasAPI(_UsdPhysics.RigidBodyAPI):
                _UsdPhysics.RigidBodyAPI.Apply(_link)
                _ma = _UsdPhysics.MassAPI.Apply(_link)
                _ma.CreateMassAttr(1.0e-3)
                _ma.CreateDiagonalInertiaAttr(_Gf.Vec3f(1.0e-5, 1.0e-5, 1.0e-5))
                print(f"    re-materialized folded mobile-base root "
                      f"{_link.GetPath()} as a tiny-mass rigid body")
            _b0.SetTargets([_link.GetPath()])

        # Re-materialize ORPHANED folded frame links. A purely-empty URDF link
        # (no geometry, no <inertial>) -- e.g. droid's `right_gripper` / `_x` /
        # `_y` / `_z` control frames -- is folded by the importer, which drops
        # both its RigidBodyAPI AND its fixed joint, leaving a bare Xform. With
        # no body and no joint, neither warp.sim nor Newton create it, so the
        # fabric cannot FK the frame. Re-materialize each URDF link that is an
        # Xform, not a rigid body, and referenced by NO joint, as a tiny-mass
        # body, then add a fixed joint from its parent prim using the Xform's
        # own local pose as the offset. (Joint-referenced folded links -- e.g.
        # mount links -- are left alone; the parsers already handle
        # those, and re-jointing them would double-parent.)
        from pxr import Gf as _Gf
        _urdf_link_names = {link.get("name")
                            for link in ET.parse(urdf_path).getroot().findall("link")}
        _joint_refs = set()
        _prim_by_name = {}
        for _p in flat_stage.Traverse():
            _prim_by_name.setdefault(_p.GetName(), _p)
            if "Joint" in _p.GetTypeName():
                for _rel in ("physics:body0", "physics:body1"):
                    _r = _p.GetRelationship(_rel)
                    for _t in (_r.GetTargets() if _r else []):
                        _joint_refs.add(_t)
        _folded = [_prim_by_name[n] for n in _urdf_link_names
                   if n in _prim_by_name
                   and _prim_by_name[n].GetTypeName() == "Xform"
                   and not _prim_by_name[n].HasAPI(_UsdPhysics.RigidBodyAPI)
                   and _prim_by_name[n].GetPath() not in _joint_refs]
        # Iteratively materialize frames whose parent is ALREADY a body (a real
        # link or an earlier-materialized frame), adding the fixed joint. This
        # walks control-point CHAINS (right_gripper -> right_gripper_x) and
        # naturally SKIPS a folded top/world frame whose parent is a scope (e.g.
        # droid's `base_link`): materializing that would create a spurious second
        # articulation root.
        _xc = UsdGeom.XformCache()
        _n_frames = 0
        _changed = True
        while _changed:
            _changed = False
            for _p in _folded:
                if _p.HasAPI(_UsdPhysics.RigidBodyAPI):
                    continue
                _par = _p.GetParent()
                if (not _par or not _par.IsValid()
                        or not _par.HasAPI(_UsdPhysics.RigidBodyAPI)):
                    continue
                _UsdPhysics.RigidBodyAPI.Apply(_p)
                _fma = _UsdPhysics.MassAPI.Apply(_p)
                _fma.CreateMassAttr(1.0e-3)
                _fma.CreateDiagonalInertiaAttr(_Gf.Vec3f(1.0e-5, 1.0e-5, 1.0e-5))
                _local = _xc.GetLocalTransformation(_p)[0]
                _t = _local.ExtractTranslation()
                _q = _local.ExtractRotationQuat()
                _im = _q.GetImaginary()
                _joint = _UsdPhysics.FixedJoint.Define(
                    flat_stage,
                    _par.GetPath().AppendChild(_p.GetName() + "_frame_joint"))
                _joint.CreateBody0Rel().SetTargets([_par.GetPath()])
                _joint.CreateBody1Rel().SetTargets([_p.GetPath()])
                _joint.CreateLocalPos0Attr(_Gf.Vec3f(*[float(v) for v in _t]))
                _joint.CreateLocalRot0Attr(_Gf.Quatf(
                    float(_q.GetReal()), float(_im[0]), float(_im[1]), float(_im[2])))
                _joint.CreateLocalPos1Attr(_Gf.Vec3f(0.0, 0.0, 0.0))
                _joint.CreateLocalRot1Attr(_Gf.Quatf(1.0, 0.0, 0.0, 0.0))
                _n_frames += 1
                _changed = True
        if _n_frames:
            print(f"    re-materialized {_n_frames} orphaned folded frame link(s) "
                  "as tiny-mass fixed bodies")

        author_base_fixture_variants(flat_stage, fixed_base,
                                     fixed_anchor_link,
                                     fixed_root_mode=fixed_root_mode)
        remove_physics_scene(flat_stage)

        # Persist the authored overrides into the package main layer, then copy
        # the WHOLE instanceable package (main .usda + referenced geometry
        # sub-files) into the destination dir, renaming the main file to the
        # requested basename. Geometry references are relative to the main
        # file's dir, so copying the package wholesale + renaming only the top
        # file keeps them valid — and downstream deltas/profiles/configs keep
        # referencing the same `usd_path`, now composing shared prototypes.
        print(f"--- saving package overrides and copying to {usd_path}")
        flat_stage.GetRootLayer().Save()
        flat_stage = None
        src_pkg_dir = os.path.dirname(generated_usd_path)
        dst_dir = os.path.dirname(usd_path)
        os.makedirs(dst_dir, exist_ok=True)
        # The importer package is a main file + shared subdirs (`payloads/`,
        # `Textures/`). Two bases can live in one directory, so those subdirs MUST
        # be unique per base -- otherwise the second import clobbers the first's
        # payloads and the first base then composes the WRONG robot. Prefix each
        # package subdir with the destination base stem and rewrite the asset
        # references (payloads/ Textures/) in every ASCII layer to match.
        stem = os.path.splitext(os.path.basename(usd_path))[0]
        subdir_renames = {}
        for f in glob.glob(os.path.join(src_pkg_dir, "*")):
            name = os.path.basename(f)
            if os.path.isdir(f):
                unique = f"{stem}__{name}"
                subdir_renames[name] = unique
                dst = os.path.join(dst_dir, unique)
                if os.path.exists(dst):
                    shutil.rmtree(dst)
                shutil.copytree(f, dst)
            else:
                shutil.copy2(f, os.path.join(dst_dir, name))
        copied_main = os.path.join(dst_dir, os.path.basename(generated_usd_path))
        if os.path.normpath(copied_main) != os.path.normpath(usd_path):
            os.replace(copied_main, usd_path)
        fix_files = [usd_path]
        for unique in subdir_renames.values():
            for root, _dirs, files in os.walk(os.path.join(dst_dir, unique)):
                fix_files += [os.path.join(root, fn) for fn in files
                              if fn.endswith((".usd", ".usda"))]
        for fp in fix_files:
            try:
                with open(fp, "r", encoding="utf-8") as fh:
                    text = fh.read()
            except (UnicodeDecodeError, OSError):
                continue  # binary crate layer -> no textual asset refs to fix
            new = text
            for old_name, unique in subdir_renames.items():
                new = new.replace(f"{old_name}/", f"{unique}/")
            if new != text:
                with open(fp, "w", encoding="utf-8") as fh:
                    fh.write(new)
        _canonicalize_default_prim(usd_path, args.robot or stem)
        deactivate_bodyless_joints(usd_path)
        shutil.rmtree(staging_dir, ignore_errors=True)

        # Inspect the SAVED USD
        s = Usd.Stage.Open(usd_path)
        prims = list(s.Traverse())
        print(f"--- saved USD prims ({len(prims)} total):")
        for p in prims[:200]:
            type_name = p.GetTypeName()
            extra = ""
            if type_name in ("Mesh",):
                points = UsdGeom.Mesh(p).GetPointsAttr().Get()
                extra = f"  ({len(points) if points else 0} pts)"
            elif type_name == "":
                # No type — likely a class or scope; mark explicitly
                extra = "  (untyped)"
            print(f"    {p.GetPath()}    [{type_name}]{extra}")
        # Companion sub-layer files referenced?
        print("--- sub-layers:")
        for sub in s.GetRootLayer().subLayerPaths:
            print(f"    {sub}")

        print(f"--- saved USD to {usd_path}")
        succeeded = True
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        # Kit can exit with status zero during close even after a failed import.
        if succeeded:
            try:
                sim_app.close()
            finally:
                os._exit(0)
        os._exit(1)


if __name__ == "__main__":
    main()
