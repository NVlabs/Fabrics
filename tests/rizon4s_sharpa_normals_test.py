"""Artist mesh replacement must not retain normals from unrelated topology."""

import sys
from pathlib import Path

import pytest
from pxr import Sdf, Usd, UsdGeom

from fabrics_sim.utils.robot_trees import robot_tree_root

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fix_rizon4s_sharpa_materials import _copy_mesh_geometry  # noqa: E402
from verify_usd_against_urdf import check_visual_normals  # noqa: E402


def _triangle(stage: Usd.Stage, path: str) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    return mesh


@pytest.mark.parametrize(
    "interpolation", ["faceVarying", "vertex", "varying", "uniform", "constant"]
)
def test_reject_plain_normals_that_do_not_describe_mesh(interpolation: str) -> None:
    stage = Usd.Stage.CreateInMemory()
    mesh = _triangle(stage, "/mesh")
    mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
    mesh.SetNormalsInterpolation(interpolation)

    errors = check_visual_normals(stage)

    assert len(errors) == 1
    assert "normals has 4" in errors[0]
    assert interpolation in errors[0]


def test_mesh_without_authored_normals_uses_renderer_generation() -> None:
    stage = Usd.Stage.CreateInMemory()
    _triangle(stage, "/mesh")
    assert check_visual_normals(stage) == []


@pytest.mark.parametrize("normal_source", ["plain", "indexed_primvar", "omitted"])
def test_validate_normals_on_instance_proxy_meshes(normal_source: str) -> None:
    source = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(source, "/asset")
    mesh = _triangle(source, "/asset/mesh")
    if normal_source == "plain":
        mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
        mesh.SetNormalsInterpolation("faceVarying")
    elif normal_source == "indexed_primvar":
        primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "normals", Sdf.ValueTypeNames.Normal3fArray, "faceVarying"
        )
        primvar.Set([(0, 0, 1)])
        primvar.SetIndices([0] * 4)
    elif normal_source != "omitted":
        raise ValueError(normal_source)

    stage = Usd.Stage.CreateInMemory()
    for path in ("/first", "/second"):
        instance = UsdGeom.Xform.Define(stage, path).GetPrim()
        instance.GetReferences().AddReference(source.GetRootLayer().identifier, "/asset")
        instance.SetInstanceable(True)
        assert instance.IsInstance()
        assert stage.GetPrimAtPath(path + "/mesh").IsInstanceProxy()
    assert all(prim.GetTypeName() != "Mesh" for prim in stage.Traverse())

    errors = check_visual_normals(stage)

    if normal_source == "omitted":
        assert errors == []
    else:
        label = "normals" if normal_source == "plain" else "primvars:normals"
        assert errors == [
            f"mesh {path}/mesh: {label} has 4 faceVarying elements, geometry needs 3"
            for path in ("/first", "/second")
        ]


def test_donor_without_normals_blocks_stale_local_and_inherited_values() -> None:
    source = Usd.Stage.CreateInMemory()
    donor = _triangle(source, "/donor")
    imported = Usd.Stage.CreateInMemory()
    imported_mesh = _triangle(imported, "/mesh")
    imported_mesh.CreateNormalsAttr([(0, 0, 1)] * 6)
    imported_mesh.SetNormalsInterpolation("faceVarying")
    inherited_primvar = UsdGeom.PrimvarsAPI(imported_mesh).CreatePrimvar(
        "normals", Sdf.ValueTypeNames.Normal3fArray, "faceVarying"
    )
    inherited_primvar.Set([(0, 0, 1)])
    inherited_primvar.SetIndices([0] * 6)
    target = Usd.Stage.CreateInMemory()
    target_mesh = UsdGeom.Mesh.Define(target, "/target")
    target_mesh.GetPrim().GetReferences().AddReference(imported.GetRootLayer().identifier, "/mesh")
    # Also cover stronger importer opinions: removing them must not reveal the reference.
    target_mesh.CreateNormalsAttr([(0, 1, 0)] * 6)
    target_mesh.GetPrim().CreateAttribute("primvars:normals", Sdf.ValueTypeNames.Normal3fArray).Set(
        [(0, 1, 0)]
    )

    _copy_mesh_geometry(donor.GetPrim(), target_mesh.GetPrim())

    assert target_mesh.GetNormalsAttr().Get() is None
    assert target_mesh.GetPrim().GetAttribute("primvars:normals").Get() is None
    assert target_mesh.GetPrim().GetAttribute("primvars:normals:indices").Get() is None
    assert check_visual_normals(target) == []
    assert list(target_mesh.GetPointsAttr().Get()) == list(donor.GetPointsAttr().Get())
    assert list(target_mesh.GetFaceVertexIndicesAttr().Get()) == [0, 1, 2]


@pytest.mark.parametrize("normal_source", ["plain", "primvar", "indexed_primvar"])
def test_sampled_normals_without_default_value_report_diagnostic(normal_source: str) -> None:
    stage = Usd.Stage.CreateInMemory()
    mesh = _triangle(stage, "/mesh")
    if normal_source == "plain":
        mesh.CreateNormalsAttr().Set([(0, 0, 1)] * 3, 1.0)
        label = "normals"
    elif normal_source in {"primvar", "indexed_primvar"}:
        primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "normals", Sdf.ValueTypeNames.Normal3fArray, "faceVarying"
        )
        primvar.Set([(0, 0, 1)] * 3, 1.0)
        if normal_source == "indexed_primvar":
            primvar.SetIndices([0, 1, 2], 1.0)
        label = "primvars:normals"
    else:
        raise ValueError(normal_source)

    assert check_visual_normals(stage) == [
        f"mesh /mesh: {label} has no default-time value; only default-time normals are validated"
    ]


_ROBOTS = Path(".")
_VISION = _ROBOTS / "urdf/rizon4s_sharpa/rizon4s_sharpa_no_spheres"


@pytest.mark.parametrize(
    "asset",
    [
        _VISION / "rizon4s_sharpa_artist_layer.usda",
        _VISION / "rizon4s_sharpa_no_spheres_generated.usd",
        _VISION / "rizon4s_sharpa_no_spheres_visual_instanceable_generated.usd",
        _ROBOTS / "USD/rizon4s_sharpa/rizon4s_sharpa.usd",
        *(
            _ROBOTS / f"USD/rizon4s_sharpa/rizon4s_sharpa_{profile}.usd"
            for profile in ("fabric", "physics", "rl", "full")
        ),
    ],
    ids=["artist", "flat", "instanceable", "base", "fabric", "physics", "rl", "full"],
)
def test_shipped_rizon_assets_have_valid_authored_wrist_normals(asset: Path) -> None:
    stage = Usd.Stage.Open(str(robot_tree_root("rizon4s_sharpa") / asset))
    assert stage
    assert check_visual_normals(stage) == []
    shells = [
        UsdGeom.Mesh(prim)
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
        if prim.IsA(UsdGeom.Mesh)
        and (prim.GetName() == "shell_6" or prim.GetPath() == Sdf.Path("/artist_layer/link7/shell"))
    ]
    assert shells
    for shell in shells:
        assert shell.GetNormalsInterpolation() == "vertex"
        normals = shell.GetNormalsAttr().Get()
        assert normals is not None
        assert len(normals) == len(shell.GetPointsAttr().Get())


def test_valid_artist_corner_normals_and_uvs_are_preserved() -> None:
    source = Usd.Stage.CreateInMemory()
    donor = _triangle(source, "/donor")
    normals = [(0, 0, 1), (0, 1, 0), (1, 0, 0)]
    donor.CreateNormalsAttr(normals)
    donor.SetNormalsInterpolation("faceVarying")
    uv = UsdGeom.PrimvarsAPI(donor).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    )
    uv.Set([(0, 0), (1, 0), (0, 1)])
    uv.SetIndices([2, 0, 1])
    target = Usd.Stage.CreateInMemory()
    copied = _triangle(target, "/target")
    stale = UsdGeom.PrimvarsAPI(copied).CreatePrimvar(
        "normals", Sdf.ValueTypeNames.Normal3fArray, "vertex"
    )
    stale.Set([(0, -1, 0)] * 3)

    _copy_mesh_geometry(donor.GetPrim(), copied.GetPrim())

    assert list(copied.GetNormalsAttr().Get()) == list(donor.GetNormalsAttr().Get())
    assert copied.GetNormalsInterpolation() == "faceVarying"
    copied_uv = UsdGeom.PrimvarsAPI(copied).GetPrimvar("st")
    assert list(copied_uv.Get()) == list(uv.Get())
    assert list(copied_uv.GetIndices()) == [2, 0, 1]
    assert not UsdGeom.PrimvarsAPI(copied).GetPrimvar("normals").HasValue()
    assert check_visual_normals(target) == []
