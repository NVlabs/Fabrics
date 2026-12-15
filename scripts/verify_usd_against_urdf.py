"""Verify a converted robot USD is complete and faithful to its URDF.

The URDF importer has silently dropped merged-link geometry and mangled mass
properties in past conversions; this check makes those losses loud. For an
unmerged conversion it asserts, against the URDF:

  * every link with an <inertial> exists as a rigid body with the URDF mass
    and the URDF inertia tensor in the orientation PhysX loads,
  * total articulated mass matches the URDF sum,
  * every link's visual mesh and collision geometry counts are at least the
    URDF's (the importer may split meshes, never drop them; primitive
    colliders count as geometry too),
  * authored visual normals describe their own geometry at default time,
  * every revolute and prismatic URDF joint exists with matching limits
    (compared in radians and meters respectively).

Bodies and joints are matched to URDF names by prim leaf name, which is
unambiguous on the flattened stages this pipeline produces but could collide
on a nested importer-raw stage that reuses leaf names across paths.

Exits non-zero on any failure.

Run with:
    python scripts/verify_usd_against_urdf.py --usd PATH --urdf PATH
"""

import argparse
import math
import sys
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from urdf_mass_props import (
    inertia_matches,
    load_urdf_mass_properties,
    loaded_inertia_tensor,
)


def load_urdf(urdf_path: str) -> dict:
    root = ET.parse(urdf_path).getroot()
    links: dict[str, dict] = {}
    for link in root.iter("link"):
        inertial = link.find("inertial")
        entry: dict = {
            "visuals": len(link.findall("visual")),
            "collisions": len(link.findall("collision")),
            "mass": None,
            "inertia": None,
        }
        if inertial is not None:
            inertia = inertial.find("inertia")
            entry["mass"] = float(inertial.find("mass").attrib["value"])
            entry["inertia"] = (
                float(inertia.attrib["ixx"]),
                float(inertia.attrib["iyy"]),
                float(inertia.attrib["izz"]),
            )
        links[link.attrib["name"]] = entry
    joints: dict[str, dict] = {}
    for joint in root.iter("joint"):
        joint_type = joint.attrib["type"]
        if joint_type not in ("revolute", "prismatic"):
            continue
        limit = joint.find("limit")
        joints[joint.attrib["name"]] = {
            "type": joint_type,
            "lo": float(limit.attrib["lower"]),
            "hi": float(limit.attrib["upper"]),
        }
    return {"links": links, "joints": joints}


def check_visual_normals(stage: Usd.Stage) -> list[str]:
    """Authored visual normals must describe their mesh's own geometry.

    USD gives ``primvars:normals`` precedence over ``normals``, so one left over
    from earlier geometry silently shadows the real normals and ships a mesh
    that shades wrong — the sort of defect that only shows up in rendered policy
    observations. Normals are optional in USD: an unauthored/blocked value
    requests renderer-generated normals instead. This static-asset verifier
    checks default time; authored normals without a default value are an error.
    """
    element_counts = {
        "faceVarying": lambda m: len(m.GetFaceVertexIndicesAttr().Get() or []),
        "vertex": lambda m: len(m.GetPointsAttr().Get() or []),
        "varying": lambda m: len(m.GetPointsAttr().Get() or []),
        "uniform": lambda m: len(m.GetFaceVertexCountsAttr().Get() or []),
        "constant": lambda _m: 1,
    }
    errors: list[str] = []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if prim.GetTypeName() != "Mesh" or prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        mesh = UsdGeom.Mesh(prim)
        primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("normals")
        has_primvar = bool(primvar and primvar.HasAuthoredValue())
        normals_attr = prim.GetAttribute("normals")
        has_normals = bool(normals_attr and normals_attr.HasAuthoredValue())
        if not has_primvar and not has_normals:
            continue
        if has_primvar:
            label = "primvars:normals"
            interpolation = primvar.GetInterpolation()
            values = primvar.Get()
            elements = primvar.GetIndices() if primvar.IsIndexed() else values
        else:
            label = "normals"
            interpolation = mesh.GetNormalsInterpolation()
            values = normals_attr.Get()
            elements = values
        if values is None or elements is None:
            errors.append(
                f"mesh {prim.GetPath()}: {label} has no default-time value; "
                "only default-time normals are validated"
            )
            continue
        authored = len(elements)
        expected = element_counts.get(interpolation)
        if expected is None:
            errors.append(
                f"mesh {prim.GetPath()}: {label} has unknown interpolation {interpolation!r}"
            )
            continue
        if authored != expected(mesh):
            errors.append(
                f"mesh {prim.GetPath()}: {label} has {authored} "
                f"{interpolation} elements, geometry needs {expected(mesh)}"
            )
    return errors


def verify(usd_path: str, urdf_path: str, urdf: dict) -> list[str]:
    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        return [f"could not open {usd_path}"]
    urdf_mass_props = load_urdf_mass_properties(urdf_path)
    errors: list[str] = []

    bodies: dict[str, Usd.Prim] = {}
    joints: dict[str, Usd.Prim] = {}
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies[prim.GetName()] = prim
        if prim.GetTypeName() in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint"):
            joints[prim.GetName()] = prim

    total_mass = 0.0
    urdf_total = 0.0
    for name, entry in urdf["links"].items():
        if entry["mass"] is not None:
            urdf_total += entry["mass"]
            if name not in bodies:
                errors.append(f"link {name}: has URDF inertial but no rigid body in USD")
                continue
            mass_api = UsdPhysics.MassAPI(bodies[name])
            mass = mass_api.GetMassAttr().Get()
            inertia = mass_api.GetDiagonalInertiaAttr().Get()
            if mass is None or not np.isclose(mass, entry["mass"], rtol=1e-3):
                errors.append(f"link {name}: mass {mass} != URDF {entry['mass']}")
            else:
                total_mass += mass
            props = urdf_mass_props[name]
            axes = mass_api.GetPrincipalAxesAttr().Get()
            # No authored principal axes means an axis-aligned tensor.
            axes_wxyz = (1.0, 0.0, 0.0, 0.0)
            if axes is not None:
                imaginary = axes.GetImaginary()
                axes_wxyz = (axes.GetReal(), imaginary[0], imaginary[1], imaginary[2])
            if inertia is None or not inertia_matches(list(inertia), axes_wxyz, props):
                loaded = (
                    loaded_inertia_tensor(list(inertia), axes_wxyz) if inertia is not None else None
                )
                errors.append(
                    f"link {name}: loads inertia "
                    f"{np.round(loaded, 8).tolist() if loaded is not None else None} "
                    f"!= URDF tensor {np.round(props.tensor, 8).tolist()}"
                )
        if name in bodies:
            n_mesh = n_coll = 0
            it = iter(Usd.PrimRange(bodies[name], Usd.TraverseInstanceProxies()))
            for prim in it:
                # Child links nest under their parent in the imported layout;
                # their geometry belongs to them, not to this link.
                if prim != bodies[name] and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    it.PruneChildren()
                    continue
                # URDF <collision> primitives (a sphere, box, cylinder) import
                # as the matching Gprim, not as a Mesh; count every geometric
                # prim that carries the collision API.
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    if prim.IsA(UsdGeom.Gprim):
                        n_coll += 1
                elif prim.GetTypeName() == "Mesh":
                    n_mesh += 1
            if n_mesh < entry["visuals"]:
                errors.append(f"link {name}: {n_mesh} visual meshes < URDF's {entry['visuals']}")
            if n_coll < entry["collisions"]:
                errors.append(
                    f"link {name}: {n_coll} collision geometries < URDF's {entry['collisions']}"
                )

    if not math.isclose(total_mass, urdf_total, rel_tol=1e-3):
        errors.append(f"total mass {total_mass:.4f} != URDF total {urdf_total:.4f}")

    errors.extend(check_visual_normals(stage))

    for name, entry in urdf["joints"].items():
        if name not in joints:
            errors.append(f"joint {name}: missing from USD")
            continue
        prim = joints[name]
        lo = prim.GetAttribute("physics:lowerLimit").Get()
        hi = prim.GetAttribute("physics:upperLimit").Get()
        # The importer authors revolute limits in degrees but prismatic limits
        # in the stage's linear unit, which already matches the URDF's meters.
        to_urdf_units = math.radians if entry["type"] == "revolute" else float
        if lo is None or hi is None:
            errors.append(f"joint {name}: unauthored limits")
        elif not (
            math.isclose(to_urdf_units(lo), entry["lo"], abs_tol=2e-3)
            and math.isclose(to_urdf_units(hi), entry["hi"], abs_tol=2e-3)
        ):
            errors.append(
                f"joint {name}: limits [{to_urdf_units(lo):.4f}, {to_urdf_units(hi):.4f}] "
                f"!= URDF [{entry['lo']:.4f}, {entry['hi']:.4f}]"
            )
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", required=True, help="USD file to verify.")
    parser.add_argument("--urdf", required=True, help="URDF to verify it against.")
    args = parser.parse_args()
    errors = verify(args.usd, args.urdf, load_urdf(args.urdf))
    if errors:
        print(f"FAILED: {len(errors)} problem(s) in {args.usd}")
        for e in errors:
            print(f"  {e}")
        sys.exit(1)
    print(f"OK: {args.usd} is complete and faithful to the URDF")


if __name__ == "__main__":
    main()
