"""Build the Rizon4s-Sharpa wrist adapter meshes from CAD.

Run with FreeCAD 1.1 (the system 0.19 build drops datum objects from the
document):

    freecadcmd -P "$PWD/src" \
        scripts/build_rizon4s_wrist_meshes.py --pass --cad /path/to/adapter.FCStd --models-dir MODELS_DIR

The wrist adapter with its printed camera mount is a PartDesign body in the
adapter CAD document passed as ``--cad``; that document is the single source of
the adapter geometry, the hand seating and the camera datum, and it is not
checked in here. FreeCAD recomputes the document, which can run Python
features embedded in it, so pass only a trusted document. This script
tessellates the body tip for the visual mesh, decimates that mesh for the
collision mesh, converts both to metres, and prints the solid's mass properties
at PLA density for the URDF inertial.

The camera's optical frame and fixed joint remain in the wrist assembly for
sensor placement. This script exports only the NVIDIA-authored adapter body;
it does not read or export a camera housing solid.
"""

import argparse
import os
import sys
from pathlib import Path

import FreeCAD as App  # noqa: N813 -- FreeCAD's module name
import Mesh
import MeshPart
import Part

from fabrics_sim.utils.path_utils import writable_models_directory

ADAPTER_BODY = "Body001"

PLA_DENSITY_KG_PER_M3 = 1240.0

# (LinearDeflection mm, AngularDeflection rad) for the visual mesh; coarser
# tessellations of this body are not watertight, so the collision mesh is a
# decimation of it instead. 2800 facets is the lowest count FreeCAD's quadric
# decimation reaches on this body while staying closed and manifold.
VISUAL_TESSELLATION = (0.05, 0.35)
COLLISION_TARGET_FACETS = 2800

MM_TO_M = App.Matrix()
MM_TO_M.scale(0.001, 0.001, 0.001)


def _write_mesh_in_metres(mesh: Mesh.Mesh, filename: str, output_dir: Path) -> None:
    mesh.transformGeometry(MM_TO_M)
    path = os.path.join(output_dir, filename)
    mesh.write(path)
    print(f"wrote {path}: {mesh.CountFacets} facets, solid={mesh.isSolid()}")


def _check_closed(mesh: Mesh.Mesh, what: str) -> Mesh.Mesh:
    if not mesh.isSolid() or mesh.hasNonManifolds():
        raise RuntimeError(f"{what} is not a closed manifold mesh")
    return mesh


def _tessellate(shape: Part.Shape, deflection: tuple[float, float]) -> Mesh.Mesh:
    linear, angular = deflection
    mesh = MeshPart.meshFromShape(
        Shape=shape, LinearDeflection=linear, AngularDeflection=angular, Relative=False
    )
    return _check_closed(mesh, f"tessellation at {deflection}")


def _decimate(mesh: Mesh.Mesh, target_facets: int) -> Mesh.Mesh:
    decimated = mesh.copy()
    decimated.decimate(target_facets)
    return _check_closed(decimated, f"decimation to {target_facets} facets")


def _report_mass_properties(solid: Part.Solid, mass: float, what: str) -> None:
    com = solid.CenterOfMass * 1e-3
    # MatrixOfInertia is already about the centre of mass, at unit density in
    # mm^5 (checked against an offset box); scale it to the given mass.
    inertia = solid.MatrixOfInertia
    scale = mass / solid.Volume * 1e-6
    names = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
    indices = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    inertia_com = {
        name: inertia.A[4 * r + k] * scale for name, (r, k) in zip(names, indices, strict=True)
    }
    print(f"{what} mass {mass:.4f} kg, com {com.x:.6f} {com.y:.6f} {com.z:.6f} m")
    print(f"{what} inertia about com:", {k: f"{v:.3e}" for k, v in inertia_com.items()})


def build_adapter_meshes(doc: App.Document, output_dir: Path) -> None:
    body = doc.getObject(ADAPTER_BODY)
    if body is None:
        raise RuntimeError(f"{doc.FileName} has no object {ADAPTER_BODY!r}")
    # The meshes are written in the body's own frame and the xacro transcribes
    # the camera datum in that frame, so the body must sit at the document
    # origin for both to agree with the flange rotation the xacro applies.
    if not body.getGlobalPlacement().isIdentity():
        raise RuntimeError(f"{ADAPTER_BODY} is not at the document origin: {body.Placement}")
    solids = body.Shape.Solids
    if len(solids) != 1:
        raise RuntimeError(f"{ADAPTER_BODY} has {len(solids)} solids, expected 1")
    solid = solids[0]
    if not solid.isValid():
        raise RuntimeError(f"{ADAPTER_BODY} solid is not valid")
    _report_mass_properties(solid, PLA_DENSITY_KG_PER_M3 * solid.Volume * 1e-9, "adapter")
    visual = _tessellate(solid, VISUAL_TESSELLATION)
    collision = _decimate(visual, COLLISION_TARGET_FACETS)
    _write_mesh_in_metres(visual, "galbot_adapter_camera_mount_visual.stl", output_dir)
    _write_mesh_in_metres(collision, "galbot_adapter_camera_mount_collision.stl", output_dir)


def cad_document(value: str) -> Path:
    """Argparse type: expand ``~`` and require an existing ``.FCStd`` file.

    The document's contents are not checked; FreeCAD opens and recomputes it, so
    pass only a trusted document.

    Args:
        value: CAD path, optionally starting with ``~``.

    Returns:
        The expanded path to the selected document.

    Raises:
        argparse.ArgumentTypeError: The path does not end in case-sensitive
            ``.FCStd`` or does not name an existing file.
    """
    document = Path(value).expanduser()
    if document.suffix != ".FCStd":
        raise argparse.ArgumentTypeError(
            f"adapter CAD must be a FreeCAD .FCStd document: {document}"
        )
    if not document.is_file():
        raise argparse.ArgumentTypeError(f"adapter CAD document not found: {document}")
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cad",
        type=cad_document,
        required=True,
        help=f"trusted FreeCAD .FCStd adapter document with {ADAPTER_BODY}",
    )
    parser.add_argument("--models-dir", type=writable_models_directory, required=True)
    args = parser.parse_args()
    output_dir = args.models_dir / "urdf/rizon4s_sharpa/meshes"
    doc = App.openDocument(str(args.cad))
    doc.recompute()
    build_adapter_meshes(doc, output_dir)


# freecadcmd executes this file directly rather than as __main__, and it
# swallows uncaught exceptions, so run unconditionally and report failures.
try:
    main()
except Exception:
    import traceback

    traceback.print_exc(file=sys.stderr)
    sys.exit(1)
