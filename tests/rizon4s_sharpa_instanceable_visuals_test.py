"""Visual instancing preserves robot paths while sharing rendered geometry."""

import os
import shutil
import sys
from pathlib import Path

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from fabrics_sim.utils.robot_trees import robot_tree_root

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
)

from make_rizon4s_sharpa_visuals_instanceable import (  # noqa: E402
    VISUAL_GEOMETRY_SCOPE,
    _define_library_parents,
    _library_path,
    convert_usd,
    make_visual_meshes_instanceable,
)

_ASSET_DIR = Path("urdf/rizon4s_sharpa/rizon4s_sharpa_no_spheres")
_BASELINE_ASSET = _ASSET_DIR / "rizon4s_sharpa_no_spheres_generated.usd"
_INSTANCEABLE_ASSET = _ASSET_DIR / "rizon4s_sharpa_no_spheres_visual_instanceable_generated.usd"


def _robot_stage() -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    robot = UsdGeom.Xform.Define(stage, "/robot").GetPrim()
    stage.SetDefaultPrim(robot)
    material = UsdShade.Material.Define(stage, "/robot/Looks/paint")

    UsdGeom.Xform.Define(stage, "/robot/link/render")
    visual = UsdGeom.Mesh.Define(stage, "/robot/link/render/visual")
    visual.CreatePointsAttr([(0.0, 0.0, 0.0)])
    UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(material)
    UsdGeom.Subset.Define(stage, "/robot/link/render/visual/painted_faces")

    collision = UsdGeom.Mesh.Define(stage, "/robot/link/collision").GetPrim()
    UsdPhysics.CollisionAPI.Apply(collision)
    return stage


def test_only_visual_meshes_become_internal_instances() -> None:
    stage = _robot_stage()

    converted = make_visual_meshes_instanceable(stage)

    visual_root = stage.GetPrimAtPath("/robot/link/render")
    visual_mesh = stage.GetPrimAtPath("/robot/link/render/visual")
    collision = stage.GetPrimAtPath("/robot/link/collision")
    assert converted == [Sdf.Path("/robot/link/render")]
    assert visual_root.IsInstance()
    assert visual_mesh.IsInstanceProxy()
    assert not collision.IsInstanceable()
    assert stage.GetPrimAtPath("/_VisualGeometry/link/render/visual").IsValid()
    references = visual_root.GetMetadata("references").GetAddedOrExplicitItems()
    assert len(references) == 1
    assert references[0].assetPath == ""
    assert references[0].primPath == Sdf.Path("/_VisualGeometry/link/render")


def test_library_definitions_stay_outside_default_prim() -> None:
    stage = _robot_stage()
    make_visual_meshes_instanceable(stage)

    robot_paths = {prim.GetPath() for prim in Usd.PrimRange(stage.GetDefaultPrim())}
    robot_visual = UsdGeom.Imageable(stage.GetPrimAtPath("/robot/link/render/visual"))
    assert Sdf.Path("/_VisualGeometry/link/render") not in robot_paths
    assert robot_visual.ComputeVisibility() == UsdGeom.Tokens.inherited


def test_robot_reference_remaps_material_and_excludes_private_library() -> None:
    asset = _robot_stage()
    make_visual_meshes_instanceable(asset)
    scene = Usd.Stage.CreateInMemory()
    robot = scene.DefinePrim("/World/Robot", "Xform")
    robot.GetReferences().AddReference(asset.GetRootLayer().identifier, "/robot")

    visual = scene.GetPrimAtPath("/World/Robot/link/render/visual")
    material, _ = UsdShade.MaterialBindingAPI(visual).ComputeBoundMaterial()
    assert visual.IsInstanceProxy()
    assert material.GetPath() == Sdf.Path("/World/Robot/Looks/paint")
    assert not scene.GetPrimAtPath("/World/Robot/_VisualGeometry").IsValid()


def test_conversion_writes_new_file_and_preserves_source(tmp_path) -> None:
    input_path = tmp_path / "source.usda"
    output_path = tmp_path / "instanceable.usda"
    stage = _robot_stage()
    assert stage.Export(str(input_path))

    assert convert_usd(str(input_path), str(output_path)) == 1

    source = Usd.Stage.Open(str(input_path))
    output = Usd.Stage.Open(str(output_path))
    assert not source.GetPrimAtPath("/robot/link/render").IsInstanceable()
    assert output.GetPrimAtPath("/robot/link/render").IsInstance()


def test_conversion_refuses_to_overwrite_source(tmp_path) -> None:
    path = tmp_path / "robot.usda"
    assert _robot_stage().Export(str(path))

    with pytest.raises(RuntimeError, match="input and output USD paths must differ"):
        convert_usd(str(path), str(path))


@pytest.mark.parametrize("texture_name", ["color.png", "color.<UDIM>.png"])
@pytest.mark.parametrize("output_directory", [".", "generated"])
@pytest.mark.parametrize("mdl_available", [False, True])
def test_converted_textures_resolve_after_asset_directory_moves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    texture_name: str,
    output_directory: str,
    mdl_available: bool,
) -> None:
    # The resolver searches the working directory independently of the USD location.
    monkeypatch.chdir(tmp_path)
    mdl_path = tmp_path / "OmniPBR.mdl"
    if mdl_available:
        mdl_path.write_text("mdl 1.0;\n")
    original = tmp_path / "original"
    textures = original / "textures"
    textures.mkdir(parents=True)
    (textures / texture_name.replace("<UDIM>", "1001")).write_bytes(b"texture fixture")
    stage = _robot_stage()
    shader = UsdShade.Shader.Define(stage, "/robot/Looks/paint/shader")
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath(f"./textures/{texture_name}")
    )
    source = original / "source.usda"
    output = original / output_directory / "instanceable.usda"
    output.parent.mkdir(exist_ok=True)
    assert stage.GetRootLayer().Export(str(source))

    convert_usd(str(source), str(output))

    relocated = tmp_path / "relocated"
    shutil.copytree(original, relocated)
    shutil.rmtree(original)
    relocated_output = relocated / output.relative_to(original)
    reopened = Usd.Stage.Open(str(relocated_output))
    mdl_asset = UsdShade.Shader(reopened.GetPrimAtPath(shader.GetPath())).GetSourceAsset("mdl")
    assert mdl_asset.path == "OmniPBR.mdl"
    assert mdl_asset.resolvedPath == (str(mdl_path) if mdl_available else "")
    value = reopened.GetAttributeAtPath("/robot/Looks/paint/shader.inputs:diffuse_texture").Get()
    assert not Path(value.path).is_absolute()
    assert (relocated_output.parent / value.path.replace("<UDIM>", "1001")).is_file()
    assert reopened.GetPrimAtPath("/robot/link/render").IsInstance()


def test_existing_geometry_library_is_rejected() -> None:
    stage = _robot_stage()
    UsdGeom.Scope.Define(stage, VISUAL_GEOMETRY_SCOPE)

    with pytest.raises(RuntimeError, match="already contains /_VisualGeometry"):
        make_visual_meshes_instanceable(stage)


def test_robot_conversion_to_another_directory_preserves_mdl_identifiers(tmp_path: Path) -> None:
    output = tmp_path / "instanceable.usdc"
    convert_usd(str(robot_tree_root("rizon4s_sharpa") / _BASELINE_ASSET), str(output))
    source = Usd.Stage.Open(str(robot_tree_root("rizon4s_sharpa") / _BASELINE_ASSET))
    converted = Usd.Stage.Open(str(output))

    shader_paths = (
        "/rizon4s_sharpa/Looks/Rizon4sArtist/Shader",
        "/rizon4s_sharpa/Looks/PrintedMount/Shader",
        "/rizon4s_sharpa/Looks/RizonStatusRing/Shader",
        "/rizon4s_sharpa/Looks/SharpaArtist/Shader",
        "/rizon4s_sharpa/Looks/SharpaShell/Shader",
        "/rizon4s_sharpa/Looks/SharpaPad/Shader",
    )
    for shader_path in shader_paths:
        for stage in (source, converted):
            shader = UsdShade.Shader(stage.GetPrimAtPath(shader_path))
            assert shader.GetSourceAsset("mdl").path == "OmniPBR.mdl"
    for stage in (source, converted):
        assert not stage.GetPrimAtPath("/rizon4s_sharpa/Looks/WristCamera")
        optical_frame = stage.GetPrimAtPath("/rizon4s_sharpa/wrist_camera_optical_frame")
        assert optical_frame.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not any(prim.IsA(UsdGeom.Mesh) for prim in Usd.PrimRange(optical_frame))


@pytest.mark.parametrize("visual_root", [Sdf.Path("/robot"), Sdf.Path("/peer/render")])
def test_library_path_rejects_non_descendants(visual_root: Sdf.Path) -> None:
    with pytest.raises(RuntimeError, match="is not below robot root"):
        _library_path(Sdf.Path("/robot"), visual_root)


@pytest.mark.parametrize(
    "library_path",
    [VISUAL_GEOMETRY_SCOPE, Sdf.Path("/OtherLibrary/link/render")],
)
def test_library_parent_creation_rejects_paths_outside_library(
    library_path: Sdf.Path,
) -> None:
    with pytest.raises(RuntimeError, match="is not below /_VisualGeometry"):
        _define_library_parents(Usd.Stage.CreateInMemory(), library_path)


def _physics_paths(stage: Usd.Stage) -> set[Sdf.Path]:
    return {
        prim.GetPath()
        for prim in Usd.PrimRange(stage.GetDefaultPrim())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI)
        or prim.HasAPI(UsdPhysics.CollisionAPI)
        or prim.IsA(UsdPhysics.Joint)
    }


def _visual_material_paths(stage: Usd.Stage) -> dict[Sdf.Path, Sdf.Path]:
    material_paths: dict[Sdf.Path, Sdf.Path] = {}
    for prim in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        material_paths[prim.GetPath()] = material.GetPath()
    return material_paths


def _world_bounds(stage: Usd.Stage) -> tuple[tuple[float, ...], tuple[float, ...]]:
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
    )
    bounds = cache.ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange()
    return tuple(bounds.GetMin()), tuple(bounds.GetMax())


def test_checked_in_asset_preserves_physics_and_instances_all_visuals() -> None:
    baseline = Usd.Stage.Open(str(robot_tree_root("rizon4s_sharpa") / _BASELINE_ASSET))
    instanceable = Usd.Stage.Open(str(robot_tree_root("rizon4s_sharpa") / _INSTANCEABLE_ASSET))
    assert baseline is not None
    assert instanceable is not None

    for stage in (baseline, instanceable):
        assert not stage.GetPrimAtPath(
            "/rizon4s_sharpa/wrist_camera_optical_frame/wrist_camera_housing"
        )
        assert not stage.GetPrimAtPath(
            "/_VisualGeometry/wrist_camera_optical_frame/wrist_camera_housing"
        )

    assert _physics_paths(instanceable) == _physics_paths(baseline)
    assert _visual_material_paths(instanceable) == _visual_material_paths(baseline)
    assert _world_bounds(instanceable) == _world_bounds(baseline)
    assert UsdGeom.GetStageMetersPerUnit(instanceable) == UsdGeom.GetStageMetersPerUnit(baseline)
    assert UsdGeom.GetStageUpAxis(instanceable) == UsdGeom.GetStageUpAxis(baseline)

    baseline_visuals = {
        prim.GetPath()
        for prim in Usd.PrimRange(baseline.GetDefaultPrim())
        if prim.IsA(UsdGeom.Mesh) and not prim.HasAPI(UsdPhysics.CollisionAPI)
    }
    instanceable_visuals = {
        prim.GetPath()
        for prim in Usd.PrimRange(
            instanceable.GetDefaultPrim(),
            Usd.TraverseInstanceProxies(),
        )
        if prim.IsA(UsdGeom.Mesh) and not prim.HasAPI(UsdPhysics.CollisionAPI)
    }
    assert len(baseline_visuals) == 45
    assert instanceable_visuals == baseline_visuals
    assert all(instanceable.GetPrimAtPath(path).IsInstanceProxy() for path in instanceable_visuals)
    assert sum(prim.IsInstance() for prim in Usd.PrimRange(instanceable.GetDefaultPrim())) == 45
    assert len(instanceable.GetPrototypes()) == 45


def test_two_checked_in_robot_references_share_visual_prototypes() -> None:
    scene = Usd.Stage.CreateInMemory()
    scene.DefinePrim("/World", "Xform")
    for index in range(2):
        robot = scene.DefinePrim(f"/World/Robot_{index}", "Xform")
        robot.GetReferences().AddReference(
            str(robot_tree_root("rizon4s_sharpa") / _INSTANCEABLE_ASSET)
        )

    assert sum(prim.IsInstance() for prim in scene.Traverse()) == 90
    assert len(scene.GetPrototypes()) == 45
    assert not scene.GetPrimAtPath("/World/Robot_0/_VisualGeometry").IsValid()


def test_checked_in_textures_are_relative_and_resolve() -> None:
    stage = Usd.Stage.Open(str(robot_tree_root("rizon4s_sharpa") / _INSTANCEABLE_ASSET))
    texture_paths: set[str] = set()
    for prim in stage.Traverse():
        for attribute in prim.GetAttributes():
            if attribute.GetTypeName() != Sdf.ValueTypeNames.Asset:
                continue
            value = attribute.Get()
            if value is not None and value.path.endswith(".png"):
                texture_paths.add(value.path)

    assert texture_paths
    for texture_path in texture_paths:
        assert not Path(texture_path).is_absolute(), texture_path
        pattern = (
            robot_tree_root("rizon4s_sharpa")
            / _ASSET_DIR
            / texture_path.replace("<UDIM>", "[0-9][0-9][0-9][0-9]")
        )
        assert list(pattern.parent.glob(pattern.name)), texture_path
