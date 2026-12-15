"""USD Physics adapter for fabrics-sim kinematics.

Newton/Warp owns USD parsing and ModelBuilder population. This module only
converts the populated builder metadata into the legacy ``UrdfInfo`` structure
used by fabrics-sim taskmaps.
"""

import os
from collections import OrderedDict
from typing import TYPE_CHECKING

import warp as wp

from fabrics_sim.prod.import_urdf import UrdfInfo
from fabrics_sim.utils.usd_variants import validate_usd_variant
from fabrics_sim.utils.warp_compat import (
    JOINT_FIXED,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
)

if TYPE_CHECKING:
    import newton
    from pxr import Usd


def _clean_label(label):
    # Task maps key bodies and joints by leaf name, not the USD prim path.
    return str(label).rsplit("/", 1)[-1]


def _builder_labels(builder, label_name):
    return [_clean_label(label) for label in getattr(builder, label_name)]


def _clear_builder_shapes(builder):
    """Remove parsed USD shapes while preserving the body/joint graph.

    Fabrics owns collision through collision spheres. Newton may still import
    USD collision/visual shape records even when visual loading is disabled;
    those shape records are not part of fabric kinematics and can mutate live
    Kit/Fabric USD state when the builder finalizes.
    """
    if not hasattr(builder, "shape_count"):
        return

    for name in dir(builder):
        if not name.startswith("shape_"):
            continue
        value = getattr(builder, name)
        if isinstance(value, list):
            value.clear()

    body_shapes = getattr(builder, "body_shapes", None)
    if isinstance(body_shapes, dict):
        body_shapes.clear()

    pairs = getattr(builder, "shape_collision_filter_pairs", None)
    if isinstance(pairs, list):
        pairs.clear()


def _joint_kind(joint_type):
    if joint_type == JOINT_REVOLUTE:
        return "revolute"
    if joint_type == JOINT_PRISMATIC:
        return "prismatic"
    if joint_type == JOINT_FIXED:
        return "fixed"
    return None


def _open_stage_with_session_variants(
    filename: str | os.PathLike[str],
    variants: dict[str, str] | None = None,
    *,
    default_base_fixture_variant: str | None = None,
) -> "Usd.Stage":
    """Open a USD for parser-only use with variant edits isolated.

    Isaac Lab may already have the same USD referenced into the live stage.
    Authoring variant selections directly onto the file/root layer sends USD
    notices that can invalidate active PhysX tensor views. Keep parser variant
    choices in an anonymous session layer instead.

    Explicit selections must exist. The parser's default base fixture only
    applies to assets that advertise that variant set; flat USDs need no variant.
    """
    try:
        from pxr import Sdf, Usd
    except ImportError as exc:
        # setup.py skips usd-core where it publishes no wheel (aarch64 Python 3.10).
        raise ImportError(
            f"Reading USD {filename} requires the pxr module from usd-core (or a running "
            "Isaac application). Install usd-core, or select URDF kinematics."
        ) from exc

    root_layer = Sdf.Layer.FindOrOpen(str(filename))
    if root_layer is None:
        raise RuntimeError(f"Could not open USD layer: {filename}")
    session_layer = Sdf.Layer.CreateAnonymous("fabrics_parser_session.usda")
    stage = Usd.Stage.Open(root_layer, session_layer)
    if stage is None:
        raise RuntimeError(f"Could not open USD stage: {filename}")

    default_prim = stage.GetDefaultPrim()
    variants = dict(variants or {})
    stage.SetEditTarget(session_layer)
    if variants and not default_prim:
        raise ValueError(f"USD {filename} needs a default prim for variant selection")
    if (
        default_base_fixture_variant is not None
        and default_prim
        and default_prim.GetVariantSets().HasVariantSet("baseFixture")
    ):
        variants.setdefault("baseFixture", default_base_fixture_variant)
    for variant_set_name, variant in variants.items():
        validate_usd_variant(default_prim, variant_set_name, variant)
        default_prim.GetVariantSet(variant_set_name).SetVariantSelection(variant)
    return stage


def _parse_usd_into_builder(
    stage: "Usd.Stage",
    builder: "newton.ModelBuilder",
    xform: wp.transform,
    include_collisions: bool,
    only_load_enabled_joints: bool,
    verbose: bool,
) -> None:
    # Newton can import a joint-rooted articulation twice when the pinned
    # body's hierarchy is outside the root joint's subtree. Keep the world
    # pin, but put the parser-only articulation root on its rigid body.
    # The session edit target leaves live Isaac stages and the file intact.
    from pxr import UsdPhysics

    for prim in stage.Traverse():
        if not (prim.IsA(UsdPhysics.FixedJoint) and prim.HasAPI(UsdPhysics.ArticulationRootAPI)):
            continue
        joint = UsdPhysics.FixedJoint(prim)
        bodies = joint.GetBody1Rel().GetTargets()
        if joint.GetBody0Rel().GetTargets() or len(bodies) != 1:
            continue
        body = stage.GetPrimAtPath(bodies[0])
        if not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"Articulation root {prim.GetPath()} pins a non-rigid body")
        prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        UsdPhysics.ArticulationRootAPI.Apply(body)
    builder.add_usd(
        stage,
        xform=xform,
        floating=False,
        only_load_enabled_joints=only_load_enabled_joints,
        verbose=verbose,
        collapse_fixed_joints=False,
        load_visual_shapes=False,
        skip_mesh_approximation=not include_collisions,
        enable_self_collisions=True,
    )
    if not include_collisions:
        _clear_builder_shapes(builder)


def _urdf_info_from_builder(builder):
    body_labels = _builder_labels(builder, "body_label")
    joint_labels = _builder_labels(builder, "joint_label")

    link_index = OrderedDict()
    for body_id, label in enumerate(body_labels):
        if label in link_index:
            raise ValueError(
                f"USD import produced duplicate body label {label!r}; "
                "fabric taskmaps require unique link names."
            )
        link_index[label] = body_id

    cspace_names = []
    cspace2link = []
    link2cspace = [-1] * len(body_labels)
    cspace_joint_limits = []
    cspace_joint_types = []
    children_map = {}
    parent_map = {}
    joint_type_map = {}

    dof_index = 0
    for joint_id, joint_type in enumerate(builder.joint_type):
        kind = _joint_kind(joint_type)
        joint_name = joint_labels[joint_id]
        if kind is None:
            raise ValueError(
                f"USD joint {joint_name!r} imported as unsupported type "
                f"{joint_type!r}. Fabric kinematics currently support fixed, "
                "revolute, and prismatic joints only."
            )

        child_body = int(builder.joint_child[joint_id])
        child_name = body_labels[child_body]
        parent_body = int(builder.joint_parent[joint_id])
        if parent_body >= 0:
            parent_name = body_labels[parent_body]
            children_map.setdefault(parent_name, []).append(child_name)
            parent_map[child_name] = parent_name

        joint_type_map[joint_name] = kind
        if kind == "fixed":
            continue

        cspace_index = len(cspace_names)
        cspace_names.append(joint_name)
        cspace2link.append(child_body)
        link2cspace[child_body] = cspace_index
        cspace_joint_types.append(kind)
        cspace_joint_limits.append(
            (
                float(builder.joint_limit_lower[dof_index]),
                float(builder.joint_limit_upper[dof_index]),
            )
        )
        dof_index += 1

    changed = True
    while changed:
        changed = False
        for joint_id, joint_type in enumerate(builder.joint_type):
            if _joint_kind(joint_type) != "fixed":
                continue
            child_body = int(builder.joint_child[joint_id])
            parent_body = int(builder.joint_parent[joint_id])
            if parent_body < 0:
                continue
            if link2cspace[child_body] >= 0 or link2cspace[parent_body] < 0:
                continue
            link2cspace[child_body] = link2cspace[parent_body]
            changed = True

    info = UrdfInfo(cspace_names, link_index, cspace2link, link2cspace, cspace_joint_limits)
    info.cspace_joint_types = cspace_joint_types
    info.children_map = children_map
    info.parent_map = parent_map
    info.joint_type_map = joint_type_map
    return info


def _mimic_info_from_usd(stage: "Usd.Stage") -> dict[str, dict[str, str | float]]:
    """Read baked mimic-joint info (``fabrics:mimic*``) from the USD.

    URDF ``<mimic>`` joints have no native USD representation, so the toolchain
    bakes them onto the joint prim as ``fabrics:mimicMaster`` (string),
    ``fabrics:mimicMultiplier`` and ``fabrics:mimicOffset`` (float). Returns
    ``{joint_name: {"master", "multiplier", "offset"}}`` -- the same shape the
    fabric's URDF mimic parser produces -- so the fabric can re-bin mimic DOFs
    onto their masters. Empty when the USD has no mimic joints.
    """
    out = {}
    for prim in stage.Traverse():
        master = prim.GetAttribute("fabrics:mimicMaster")
        if not (master and master.IsValid() and master.Get()):
            continue
        mult = prim.GetAttribute("fabrics:mimicMultiplier")
        off = prim.GetAttribute("fabrics:mimicOffset")
        out[prim.GetName()] = {
            "master": master.Get(),
            "multiplier": float(mult.Get()) if mult and mult.Get() is not None else 1.0,
            "offset": float(off.Get()) if off and off.Get() is not None else 0.0,
        }
    return out


def _synthesize_offset_frames(builder: "newton.ModelBuilder", stage: "Usd.Stage") -> int:
    """Add a massless fixed-joint FK frame to the builder for each baked visual
    task frame (``fabrics:offsetFrame``).

    The fabric asset keeps collision spheres + palm/control points as pure-visual
    prims (``UsdGeom.Sphere`` / marker ``Xform``) parented under their link --
    preserving the URDF chain (a frame may parent under another frame). To keep
    the fabric's kinematics + taskmaps UNCHANGED (they FK these frames by name),
    we reconstruct each as a kinematic frame here at parse time: a massless body
    fixed-jointed to its parent body (a real link or an earlier synthesized
    frame) at the prim's local transform. Newton's ``Traverse`` is pre-order, so
    a frame's parent body always exists before the frame is added. The bodies
    carry ~zero mass so they don't perturb the inertial model.
    """
    from pxr import UsdGeom

    cache = UsdGeom.XformCache()
    labels = _builder_labels(builder, "body_label")
    name_to_body = {label: idx for idx, label in enumerate(labels)}

    # Each synthesized joint extends its parent's articulation.
    art_of_body = {
        builder.joint_child[j]: builder.joint_articulation[j] for j in range(builder.joint_count)
    }

    added = 0
    for prim in stage.Traverse():
        flag = prim.GetAttribute("fabrics:offsetFrame")
        if not (flag and flag.IsValid() and flag.Get()):
            continue
        name = prim.GetName()
        parent_name = prim.GetParent().GetName()
        if parent_name not in name_to_body:
            raise ValueError(
                f"baked frame {name!r} parents under {parent_name!r}, which is "
                f"not a kinematic body in {stage.GetRootLayer().identifier}"
            )
        local, _ = cache.GetLocalTransformation(prim)  # relative to parent prim
        t = local.ExtractTranslation()
        q = local.ExtractRotationQuat()  # Gf.Quat (real, imag xyz)
        im = q.GetImaginary()
        xform = wp.transform(
            wp.vec3(float(t[0]), float(t[1]), float(t[2])),
            wp.quat(float(im[0]), float(im[1]), float(im[2]), float(q.GetReal())),
        )
        # add_link leaves joint creation to us; add_body would add a free root.
        child = builder.add_link(mass=1.0e-9, label=name)
        jid = builder.add_joint_fixed(
            parent=name_to_body[parent_name],
            child=child,
            parent_xform=xform,
            label=name + "_joint",
        )
        art = art_of_body[name_to_body[parent_name]]
        builder.joint_articulation[jid] = art
        art_of_body[child] = art
        name_to_body[name] = child
        added += 1
    return added


def parse_usd_annotated(
    filename: str | os.PathLike[str],
    builder: "newton.ModelBuilder",
    xform: wp.transform,
    floating: bool = False,
    density: float = 0.0,
    stiffness: float = 100.0,
    damping: float = 10.0,
    armature: float = 0.0,
    shape_ke: float = 1.0e4,
    shape_kd: float = 1.0e3,
    shape_kf: float = 1.0e2,
    shape_mu: float = 0.25,
    limit_ke: float = 100.0,
    limit_kd: float = 10.0,
    include_collisions: bool = True,
    only_load_enabled_joints: bool = True,
    verbose: bool = False,
    base_fixture_variant: str | None = None,
    usd_variants: dict[str, str] | None = None,
) -> UrdfInfo:
    """Parse USD with Newton in-process, using an isolated session layer.

    Start an Isaac application before calling this when rendering; Newton must
    use the USD libraries already loaded by Kit.
    """
    if not hasattr(builder, "add_usd"):
        raise TypeError(
            "USD kinematics require a Newton ModelBuilder; legacy warp.sim is unsupported"
        )

    if verbose:
        print("usd loading:", filename)
    variants = dict(usd_variants or {})
    if base_fixture_variant is not None:
        variants.setdefault("baseFixture", base_fixture_variant)
    # Floating preserves the natural tree direction for mobile-base DOFs;
    # add_usd(floating=False) still fixes the root. Explicit selections win.
    stage = _open_stage_with_session_variants(
        filename, variants, default_base_fixture_variant="floating"
    )
    _parse_usd_into_builder(
        stage,
        builder,
        xform,
        include_collisions,
        only_load_enabled_joints,
        verbose,
    )
    _synthesize_offset_frames(builder, stage)
    info = _urdf_info_from_builder(builder)
    info.source_path = os.path.abspath(filename)
    info.source_type = "usd"
    root = stage.GetDefaultPrim()
    info.usd_variants = dict(root.GetVariantSets().GetAllVariantSelections()) if root else {}
    info.mimics_raw = _mimic_info_from_usd(stage)
    from fabrics_sim.utils.usd_collision_spheres import read_collision_spheres

    info.collision_spheres = (
        read_collision_spheres(stage)
        if root and root.GetRelationship("fabrics:collisionSpheres") else None
    )
    return info
