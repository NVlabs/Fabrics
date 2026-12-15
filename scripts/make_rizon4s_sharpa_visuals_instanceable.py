"""Create a single-file Rizon-Sharpa USD with instanceable visual geometry.

The generated robot remains a normal articulation: rigid bodies, joints, and
collision meshes stay directly authored below the default prim. Only rendered
geometry wrappers are moved to a private geometry library and referenced back
into their original paths as native USD instances.
"""

import argparse
import os
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

# Keeping the library outside the default robot prim prevents external robot
# references from composing a separate copy of the geometry library per clone.
VISUAL_GEOMETRY_SCOPE = Sdf.Path("/_VisualGeometry")


def _library_path(robot_root: Sdf.Path, visual_root: Sdf.Path) -> Sdf.Path:
    if visual_root == robot_root or not visual_root.HasPrefix(robot_root):
        raise RuntimeError(f"visual root {visual_root} is not below robot root {robot_root}")
    relative_path = visual_root.MakeRelativePath(robot_root)
    return VISUAL_GEOMETRY_SCOPE.AppendPath(relative_path)


def _define_library_parents(stage: Usd.Stage, path: Sdf.Path) -> None:
    if path == VISUAL_GEOMETRY_SCOPE or not path.HasPrefix(VISUAL_GEOMETRY_SCOPE):
        raise RuntimeError(f"library path {path} is not below {VISUAL_GEOMETRY_SCOPE}")
    parent_paths: list[Sdf.Path] = []
    parent = path.GetParentPath()
    while parent != VISUAL_GEOMETRY_SCOPE:
        parent_paths.append(parent)
        parent = parent.GetParentPath()
    for parent_path in reversed(parent_paths):
        stage.DefinePrim(parent_path, "Scope")


def _visual_instance_roots(robot_root: Usd.Prim) -> list[Sdf.Path]:
    visual_meshes = [
        prim
        for prim in Usd.PrimRange(robot_root)
        if prim.IsA(UsdGeom.Mesh) and not prim.HasAPI(UsdPhysics.CollisionAPI)
    ]
    if not visual_meshes:
        raise RuntimeError(f"input USD has no non-collision meshes below {robot_root.GetPath()}")

    visual_roots: list[Sdf.Path] = []
    for mesh in visual_meshes:
        wrapper = mesh.GetParent()
        if not wrapper.IsA(UsdGeom.Xform):
            raise RuntimeError(f"visual mesh {mesh.GetPath()} is not wrapped by an Xform")
        wrapper_meshes = [
            prim.GetPath() for prim in Usd.PrimRange(wrapper) if prim.IsA(UsdGeom.Mesh)
        ]
        if wrapper_meshes != [mesh.GetPath()]:
            raise RuntimeError(
                f"visual wrapper {wrapper.GetPath()} must contain exactly its one visual mesh"
            )
        physics_prims = [
            prim.GetPath()
            for prim in Usd.PrimRange(wrapper)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI)
            or prim.HasAPI(UsdPhysics.CollisionAPI)
            or prim.IsA(UsdPhysics.Joint)
        ]
        if physics_prims:
            raise RuntimeError(
                f"visual wrapper {wrapper.GetPath()} contains physics prims: {physics_prims}"
            )
        visual_roots.append(wrapper.GetPath())

    if len(set(visual_roots)) != len(visual_roots):
        raise RuntimeError("multiple visual meshes resolved to the same instance root")
    return visual_roots


def _validate_instanceable_visuals(stage: Usd.Stage, visual_roots: list[Sdf.Path]) -> None:
    missing_instances = [
        path for path in visual_roots if not stage.GetPrimAtPath(path).IsInstance()
    ]
    if missing_instances:
        raise RuntimeError(f"visual meshes did not compose as instances: {missing_instances}")

    instanceable_physics = [
        prim.GetPath()
        for prim in Usd.PrimRange(stage.GetDefaultPrim())
        if prim.IsInstanceable()
        and (
            prim.HasAPI(UsdPhysics.RigidBodyAPI)
            or prim.HasAPI(UsdPhysics.CollisionAPI)
            or prim.IsA(UsdPhysics.Joint)
        )
    ]
    if instanceable_physics:
        raise RuntimeError(
            f"physics prims unexpectedly became instanceable: {instanceable_physics}"
        )


def make_visual_meshes_instanceable(stage: Usd.Stage) -> list[Sdf.Path]:
    """Replace rendered geometry wrappers with same-file native USD instances.

    Args:
        stage: Flattened Rizon-Sharpa stage to transform.

    Returns:
        Paths of the visual wrappers made instanceable.

    Raises:
        RuntimeError: If the stage is missing required structure or cannot be
            transformed safely.
    """
    robot_root = stage.GetDefaultPrim()
    if not robot_root.IsValid():
        raise RuntimeError("input USD has no default robot prim")
    if stage.GetPrimAtPath(VISUAL_GEOMETRY_SCOPE).IsValid():
        raise RuntimeError(f"input USD already contains {VISUAL_GEOMETRY_SCOPE}")

    visual_roots = _visual_instance_roots(robot_root)

    stage.DefinePrim(VISUAL_GEOMETRY_SCOPE, "Scope")
    layer = stage.GetRootLayer()
    for visual_root in visual_roots:
        library_path = _library_path(robot_root.GetPath(), visual_root)
        _define_library_parents(stage, library_path)
        if not Sdf.CopySpec(layer, visual_root, layer, library_path):
            raise RuntimeError(f"failed to copy visual root {visual_root} to {library_path}")
        stage.RemovePrim(visual_root)
        instance = stage.DefinePrim(visual_root, "Xform")
        instance.GetReferences().AddInternalReference(library_path)
        if not instance.SetInstanceable(True):
            raise RuntimeError(f"failed to mark visual root instanceable: {visual_root}")

    _validate_instanceable_visuals(stage, visual_roots)
    return visual_roots


def convert_usd(input_path: str, output_path: str) -> int:
    """Write an instanceable-visual copy of a flattened robot USD.

    Args:
        input_path: Existing flattened robot USD.
        output_path: New single-file USD to create.

    Returns:
        Number of visual wrappers made instanceable.

    Raises:
        RuntimeError: If paths are invalid or the output cannot be exported.
    """
    # Lexical paths: relative asset paths anchor where the caller named the layer, which may be a
    # link (the Hugging Face cache links each file to a blob).
    source = Path(os.path.abspath(input_path))
    destination = Path(os.path.abspath(output_path))
    if source.resolve() == destination.resolve():
        raise RuntimeError("input and output USD paths must differ")
    if not source.is_file():
        raise RuntimeError(f"input USD does not exist: {source}")
    if not destination.parent.is_dir():
        raise RuntimeError(f"output directory does not exist: {destination.parent}")

    stage = Usd.Stage.Open(str(source))
    if stage is None:
        raise RuntimeError(f"could not open input USD: {source}")
    visual_paths = make_visual_meshes_instanceable(stage)
    layer = stage.GetRootLayer()

    def relative_asset_path(asset_path: str) -> str:
        # Sdf preserves unresolved search identifiers such as OmniPBR.mdl.
        anchored = Sdf.ComputeAssetPathRelativeToLayer(layer, asset_path)
        if Path(anchored).is_absolute():
            return os.path.relpath(anchored, destination.parent)
        return asset_path

    # Stage.Export flattens asset paths to build-machine absolutes. The input
    # is already flattened; exporting its layer preserves portable references.
    UsdUtils.ModifyAssetPaths(layer, relative_asset_path)
    if not layer.Export(str(destination)):
        raise RuntimeError(f"failed to export instanceable USD: {destination}")
    return len(visual_paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="flattened source robot USD")
    parser.add_argument("--output", required=True, help="instanceable robot USD to create")
    args = parser.parse_args()
    count = convert_usd(args.input, args.output)
    print(f"Made {count} visual geometry wrappers instanceable in {args.output}")


if __name__ == "__main__":
    main()
