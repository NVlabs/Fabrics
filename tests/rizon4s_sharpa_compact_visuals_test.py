"""Compaction must preserve shading, UV seams, instances and physical assets."""

import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import ArrayLike
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdSkel

from fabrics_sim.utils.robot_trees import robot_tree_root

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compact_rizon4s_sharpa_visuals import compact_visual_meshes, convert_usd  # noqa: E402


def visual_mesh(stage: Usd.Stage) -> tuple[UsdGeom.Mesh, UsdGeom.Primvar]:
    UsdGeom.Xform.Define(stage, "/_VisualGeometry")
    UsdGeom.Xform.Define(stage, "/_VisualGeometry/piece")
    mesh = UsdGeom.Mesh.Define(stage, "/_VisualGeometry/piece/mesh")
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3] * 4)
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3] * 2)
    mesh.CreateNormalsAttr([(0, 0, 1)] * 6 + [(1, 0, 0)] * 6)
    mesh.SetNormalsInterpolation("faceVarying")
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    )
    uv.Set([(0, 0), (1, 0), (1, 1), (0, 1), (0.25, 0)])
    uv.SetIndices([0, 1, 2, 4, 2, 3] * 2)
    return mesh, uv


def test_export_preserves_corners_materials_physics_and_instances(tmp_path: Path) -> None:
    source = tmp_path / "robot.usda"
    stage = Usd.Stage.CreateNew(str(source))
    root = UsdGeom.Xform.Define(stage, "/Robot").GetPrim()
    stage.SetDefaultPrim(root)
    mesh, uv = visual_mesh(stage)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    corners = np.asarray(mesh.GetPointsAttr().Get())[indices]
    normals = np.asarray(mesh.GetNormalsAttr().Get())
    coordinates = np.asarray(uv.ComputeFlattened())
    material = UsdShade.Material.Define(stage, "/Material")
    subset = UsdGeom.Subset.CreateGeomSubset(mesh, "paint", "face", [1, 3])
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
    color = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "displayColor", Sdf.ValueTypeNames.Color3fArray, "uniform"
    )
    color.Set([(1, 0, 0)] * 4)
    for name in ("a", "b"):
        prim = UsdGeom.Xform.Define(stage, f"/Robot/{name}").GetPrim()
        prim.GetReferences().AddInternalReference("/_VisualGeometry/piece")
        prim.SetInstanceable(True)
    body = UsdGeom.Xform.Define(stage, "/Robot/body").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdPhysics.MassAPI.Apply(body).CreateMassAttr(2.0)
    collider = UsdGeom.Cube.Define(stage, "/Robot/body/collider")
    collider.CreateSizeAttr(0.1)
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    stage.GetRootLayer().Save()
    original = source.read_bytes()
    prepared = tmp_path / "compact.usd"
    assert convert_usd(str(source), str(prepared)) == 1
    assert prepared.read_bytes().startswith(b"PXR-USDC")
    fixed = Usd.Stage.Open(str(prepared))
    for name in ("a", "b"):
        assert fixed.GetPrimAtPath(f"/Robot/{name}").IsInstance()
        result = UsdGeom.Mesh(fixed.GetPrimAtPath(f"/Robot/{name}/mesh"))
        remapped = np.asarray(result.GetFaceVertexIndicesAttr().Get())
        assert len(result.GetNormalsAttr().Get()) < len(normals)
        assert result.GetNormalsInterpolation() == "vertex"
        np.testing.assert_array_equal(np.asarray(result.GetPointsAttr().Get())[remapped], corners)
        np.testing.assert_array_equal(np.asarray(result.GetNormalsAttr().Get())[remapped], normals)
        new_uv = UsdGeom.PrimvarsAPI(result).GetPrimvar("st")
        assert new_uv.GetInterpolation() == "vertex"
        assert not new_uv.IsIndexed()
        np.testing.assert_array_equal(np.asarray(new_uv.Get())[remapped], coordinates)
        assert result.GetFaceVertexCountsAttr().Get() == mesh.GetFaceVertexCountsAttr().Get()
        assert UsdGeom.PrimvarsAPI(result).GetPrimvar("displayColor").Get() == color.Get()
        new_subset = result.GetPrim().GetChild("paint")
        assert UsdGeom.Subset(new_subset).GetIndicesAttr().Get() == [1, 3]
        assert (
            UsdShade.MaterialBindingAPI(new_subset).ComputeBoundMaterial()[0].GetPath()
            == "/Material"
        )
    assert len(fixed.GetPrototypes()) == 1
    # Every physics property (and the body's subtree) stays byte-for-byte equal.
    assert fixed.GetRootLayer().GetPrimAtPath("/Robot/body").GetAsText() == (
        stage.GetRootLayer().GetPrimAtPath("/Robot/body").GetAsText()
    )
    assert source.read_bytes() == original
    assert compact_visual_meshes(fixed.GetPrimAtPath("/_VisualGeometry")) == 0


@pytest.mark.parametrize(
    "kind",
    [
        "subdivision",
        "animated",
        "vertex",
        "velocity",
        "collision",
        "skinned",
        "point_subset",
        "integer_primvar",
        "sparse_primvar",
        "override_normals",
        "malformed_normals",
    ],
)
def test_unsupported_mesh_is_unchanged(kind: str) -> None:
    stage = Usd.Stage.CreateInMemory()
    mesh, uv = visual_mesh(stage)
    prim = mesh.GetPrim()
    if kind == "subdivision":
        mesh.GetSubdivisionSchemeAttr().Set("catmullClark")
    elif kind == "animated":
        mesh.GetPointsAttr().Set(mesh.GetPointsAttr().Get(), 1)
    elif kind == "vertex":
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "weight", Sdf.ValueTypeNames.FloatArray, "vertex"
        ).Set([1.0] * 4)
    elif kind == "velocity":
        mesh.CreateVelocitiesAttr([(0, 0, 1)] * 4)
    elif kind == "collision":
        UsdPhysics.CollisionAPI.Apply(prim)
    elif kind == "skinned":
        UsdSkel.BindingAPI.Apply(prim)
    elif kind == "point_subset":
        UsdGeom.Subset.CreateGeomSubset(mesh, "points", "point", [1])
    elif kind == "integer_primvar":
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "label", Sdf.ValueTypeNames.IntArray, "faceVarying"
        ).Set([1] * 12)
    elif kind == "sparse_primvar":
        uv.SetUnauthoredValuesIndex(4)
    elif kind == "override_normals":
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "normals", Sdf.ValueTypeNames.Normal3fArray, "uniform"
        ).Set([(0, 1, 0)] * 4)
    elif kind == "malformed_normals":
        mesh.GetNormalsAttr().Set([(0, 0, 1)])
    before = stage.GetRootLayer().ExportToString()
    assert compact_visual_meshes(stage.GetPrimAtPath("/_VisualGeometry")) == 0
    assert stage.GetRootLayer().ExportToString() == before


def test_inherited_constant_primvar_remains_on_parent() -> None:
    stage = Usd.Stage.CreateInMemory()
    mesh, _ = visual_mesh(stage)
    parent = mesh.GetPrim().GetParent()
    color = UsdGeom.PrimvarsAPI(parent).CreatePrimvar(
        "displayColor", Sdf.ValueTypeNames.Color3fArray, "constant"
    )
    color.Set([(0.1, 0.2, 0.3)])
    before = color.GetAttr().GetAllAuthoredMetadata()
    assert compact_visual_meshes(stage.GetPrimAtPath("/_VisualGeometry")) == 1
    assert color.GetAttr().GetAllAuthoredMetadata() == before
    assert not mesh.GetPrim().GetAttribute("primvars:displayColor").HasAuthoredValueOpinion()


def test_textures_remain_relative_and_resolve_after_moving_bundle(tmp_path: Path) -> None:
    import shutil

    original = tmp_path / "original"
    original.mkdir()
    (original / "textures").mkdir()
    texture = original / "textures/albedo.1001.png"
    texture.write_bytes(b"unchanged texture fixture")
    stage = Usd.Stage.CreateNew(str(original / "source.usda"))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Robot").GetPrim())
    visual_mesh(stage)
    shader = UsdShade.Shader.Define(stage, "/Robot/Looks/Shader")
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("textures/albedo.<UDIM>.png")
    )
    stage.GetRootLayer().Save()
    convert_usd(str(original / "source.usda"), str(original / "compact.usd"))
    moved = tmp_path / "moved"
    shutil.move(original, moved)
    reopened = Usd.Stage.Open(str(moved / "compact.usd"))
    texture_path = (
        UsdShade.Shader(reopened.GetPrimAtPath(shader.GetPath()))
        .GetInput("diffuse_texture")
        .Get()
        .path
    )
    assert texture_path == "textures/albedo.<UDIM>.png"
    assert (
        moved / texture_path.replace("<UDIM>", "1001")
    ).read_bytes() == b"unchanged texture fixture"
    assert (
        UsdShade.Shader(reopened.GetPrimAtPath(shader.GetPath())).GetSourceAsset("mdl").path
        == "OmniPBR.mdl"
    )


def test_missing_library_and_in_place_conversion_fail(tmp_path: Path) -> None:
    path = tmp_path / "robot.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Robot").GetPrim())
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="must differ"):
        convert_usd(str(path), str(path))
    with pytest.raises(ValueError, match="Missing visual"):
        convert_usd(str(path), str(tmp_path / "out.usd"))


def test_checked_in_asset_preserves_every_corner_and_other_authored_properties(
    tmp_path: Path,
) -> None:
    import posixpath

    directory = robot_tree_root("rizon4s_sharpa") / "urdf/rizon4s_sharpa/rizon4s_sharpa_no_spheres"
    source = directory / "rizon4s_sharpa_no_spheres_visual_instanceable_generated.usd"
    output = directory / "rizon4s_sharpa_no_spheres_visual_instanceable_compact_generated.usd"
    before, after = Usd.Stage.Open(str(source)), Usd.Stage.Open(str(output))
    assert before.GetDefaultPrim().GetPath() == after.GetDefaultPrim().GetPath()
    assert (
        before.GetRootLayer().pseudoRoot.ListInfoKeys()
        == after.GetRootLayer().pseudoRoot.ListInfoKeys()
    )
    for key in before.GetRootLayer().pseudoRoot.ListInfoKeys():
        assert before.GetRootLayer().pseudoRoot.GetInfo(
            key
        ) == after.GetRootLayer().pseudoRoot.GetInfo(key)
    changed = 0

    def corners(mesh: UsdGeom.Mesh, values: ArrayLike, interpolation: str) -> np.ndarray:
        array = np.asarray(values)
        if interpolation in ("vertex", "varying"):
            return array[np.asarray(mesh.GetFaceVertexIndicesAttr().Get())]
        return array

    for prim in before.Traverse():
        result = after.GetPrimAtPath(prim.GetPath())
        assert result and prim.GetAllAuthoredMetadata() == result.GetAllAuthoredMetadata()
        for rel in prim.GetAuthoredRelationships():
            assert rel.GetTargets() == result.GetRelationship(rel.GetName()).GetTargets()
        compacted = (
            prim.IsA(UsdGeom.Mesh)
            and UsdGeom.Mesh(prim).GetNormalsInterpolation()
            != UsdGeom.Mesh(result).GetNormalsInterpolation()
        )
        permitted = set()
        if compacted:
            assert prim.GetPath().HasPrefix("/_VisualGeometry")
            a, b = UsdGeom.Mesh(prim), UsdGeom.Mesh(result)
            np.testing.assert_array_equal(
                corners(a, a.GetPointsAttr().Get(), "vertex"),
                corners(b, b.GetPointsAttr().Get(), "vertex"),
            )
            np.testing.assert_array_equal(
                corners(a, a.GetNormalsAttr().Get(), a.GetNormalsInterpolation()),
                corners(b, b.GetNormalsAttr().Get(), b.GetNormalsInterpolation()),
            )
            permitted = {"points", "faceVertexIndices", "normals"}
            for av in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
                bv = UsdGeom.PrimvarsAPI(result).GetPrimvar(av.GetPrimvarName())
                np.testing.assert_array_equal(
                    corners(a, av.ComputeFlattened(), av.GetInterpolation()),
                    corners(b, bv.ComputeFlattened(), bv.GetInterpolation()),
                )
                if av.GetInterpolation() == "faceVarying":
                    permitted.update((av.GetAttr().GetName(), av.GetIndicesAttr().GetName()))
            changed += 1
        for attr in prim.GetAuthoredAttributes():
            if attr.GetName() in permitted:
                continue
            a, b = attr.Get(), result.GetAttribute(attr.GetName()).Get()
            if isinstance(a, Sdf.AssetPath):
                assert posixpath.normpath(a.path) == posixpath.normpath(b.path)
            else:
                assert a == b, attr.GetPath()
            assert {k: v for k, v in attr.GetAllAuthoredMetadata().items() if k != "default"} == {
                k: v
                for k, v in result.GetAttribute(attr.GetName()).GetAllAuthoredMetadata().items()
                if k != "default"
            }
    assert changed == 22
    assert sum(p.IsInstance() for p in after.Traverse()) == 45
    assert len(after.GetPrototypes()) == 45
    assert output.stat().st_size < source.stat().st_size * 0.65
    # Re-run the public generator and compare composed contents after relocating textures.
    regenerated = tmp_path / output.name
    assert convert_usd(str(source), str(regenerated)) == changed
    replay = Usd.Stage.Open(str(regenerated))
    for prim in after.Traverse():
        for attr in prim.GetAuthoredAttributes():
            a, b = attr.Get(), replay.GetAttributeAtPath(attr.GetPath()).Get()
            if isinstance(a, Sdf.AssetPath) and a.path.startswith("textures/"):
                assert (directory / a.path).resolve() == (tmp_path / b.path).resolve()
            else:
                assert a == b, attr.GetPath()
