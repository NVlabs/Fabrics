"""Lossless attribute compaction for static, polygonal robot visual meshes."""

import argparse
import os
from pathlib import Path

import numpy as np
from make_rizon4s_sharpa_visuals_instanceable import VISUAL_GEOMETRY_SCOPE
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdSkel, UsdUtils, Vt


def compact_visual_meshes(root: Usd.Prim) -> int:
    """Share identical corner attributes without smoothing hard edges or UV seams.

    Operate on the authored visual library before instancing. Vertex identity
    includes the original point index and the exact normal/primvar bits, so
    every face retains its positions, normals and texture coordinates. Keep
    face ordering, material subsets and bindings intact. Skip subdivision,
    animated, skinned and otherwise unsupported meshes instead of changing
    their interpolation or vertex-indexed data.

    Args:
        root: Authored visual library to compact. Collision geometry must be
            outside this subtree; CollisionAPI meshes are also excluded.

    Returns:
        Number of compacted meshes.
    """
    if not root:
        raise ValueError("Missing visual geometry library")
    changed = 0
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh) or prim.IsInstanceProxy():
            continue
        mesh = UsdGeom.Mesh(prim)
        if (
            mesh.GetSubdivisionSchemeAttr().Get() != "none"
            or mesh.GetNormalsInterpolation() != "faceVarying"
            or prim.HasAPI(UsdPhysics.CollisionAPI)
            or prim.HasAPI(UsdSkel.BindingAPI)
            or any(attr.GetNumTimeSamples() for attr in prim.GetAttributes())
            or any(
                attr.Get()
                for attr in (
                    mesh.GetVelocitiesAttr(),
                    mesh.GetAccelerationsAttr(),
                    mesh.GetCornerIndicesAttr(),
                    mesh.GetCreaseIndicesAttr(),
                )
            )
            or any(
                subset.GetElementTypeAttr().Get() != "face"
                for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh)
            )
        ):
            continue
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        normals = mesh.GetNormalsAttr().Get()
        if (
            normals is None
            or not len(indices)
            or len(normals) != len(indices)
            or points.ndim != 2
            or indices.min() < 0
            or indices.max() >= len(points)
        ):
            continue
        normals = np.asarray(normals, dtype=np.float32)
        parts = [indices[:, None], normals.view(np.int32)]
        primvars = []
        for var in UsdGeom.PrimvarsAPI(prim).FindPrimvarsWithInheritance():
            # A primvars:normals opinion overrides the mesh normals attribute.
            if var.GetPrimvarName() == "normals" or var.GetInterpolation() in ("vertex", "varying"):
                break
            if var.GetInterpolation() != "faceVarying":
                continue
            values = np.asarray(var.ComputeFlattened())
            if (
                var.GetElementSize() != 1
                or var.GetUnauthoredValuesIndex() != -1
                or values.dtype != np.float32
                or values.ndim == 0
                or len(values) != len(indices)
                or var.GetAttr().GetNumTimeSamples()
                or (var.IsIndexed() and var.GetIndicesAttr().GetNumTimeSamples())
            ):
                break
            parts.append(values.reshape(len(indices), -1).view(np.int32))
            primvars.append((var, values))
        else:
            _, selected, remapped = np.unique(
                np.concatenate(parts, axis=1), axis=0, return_index=True, return_inverse=True
            )
            if len(selected) >= len(indices):
                continue
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points[indices[selected]]))
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(remapped.astype(np.int32)))
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals[selected]))
            mesh.SetNormalsInterpolation("vertex")
            for var, values in primvars:
                var.Set(type(var.Get()).FromNumpy(values[selected]))
                var.SetInterpolation("vertex")
                if var.IsIndexed():
                    var.BlockIndices()
            changed += 1
    return changed


def convert_usd(input_path: str, output_path: str) -> int:
    """Export a compact binary USD without modifying the source or its textures.

    Args:
        input_path: Single-layer instanceable robot asset.
        output_path: Destination USD, normally beside the source and textures.

    Returns:
        Number of compacted meshes.

    Raises:
        ValueError: If paths or the source layer structure are unsuitable.
        RuntimeError: If export fails.
    """
    # Lexical paths: relative asset paths anchor where the caller named the layer, which may be a
    # link (the Hugging Face cache links each file to a blob).
    source = Path(os.path.abspath(input_path))
    destination = Path(os.path.abspath(output_path))
    if source.resolve() == destination.resolve():
        raise ValueError("Input and output USD paths must differ")
    if not source.is_file() or not destination.parent.is_dir():
        raise ValueError("Input USD and output directory must exist")
    original = Sdf.Layer.FindOrOpen(str(source))
    if original.subLayerPaths:
        raise ValueError("Expected a single-layer instanceable asset")
    layer = Sdf.Layer.CreateAnonymous()
    layer.TransferContent(original)
    stage = Usd.Stage.Open(layer)
    if not stage.GetDefaultPrim():
        raise ValueError("Input USD must have a default robot prim")
    count = compact_visual_meshes(stage.GetPrimAtPath(VISUAL_GEOMETRY_SCOPE))

    def relative_asset_path(value: str) -> str:
        anchored = Sdf.ComputeAssetPathRelativeToLayer(original, value)
        if "<UDIM>" in value and not Path(value).is_absolute():
            anchored = str(source.parent / value)
        if Path(anchored).is_absolute():
            return os.path.relpath(anchored, destination.parent)
        return value

    UsdUtils.ModifyAssetPaths(layer, relative_asset_path)
    if not layer.Export(str(destination), args={"format": "usdc"}):
        raise RuntimeError(f"Failed to export compact USD: {destination}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Instanceable source robot USD")
    parser.add_argument("--output", required=True, help="Compact binary USD to create")
    args = parser.parse_args()
    count = convert_usd(args.input, args.output)
    print(f"Compacted {count} visual meshes in {args.output}")


if __name__ == "__main__":
    main()
