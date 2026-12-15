"""Robot shaders expose runtime randomization inputs before renderer startup."""

import sys
from contextlib import nullcontext
from pathlib import Path

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from fabrics_sim.utils.robot_trees import robot_tree_root

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))

from fix_rizon4s_sharpa_materials import (  # noqa: E402
    SHARPA_PAD_DIFFUSE,
    SHARPA_PAD_MATERIAL,
    SHARPA_PAD_ROUGHNESS,
    SHARPA_SHELL_DIFFUSE,
    SHARPA_SHELL_MATERIAL,
    SHARPA_SHELL_METALLIC,
    SHARPA_SHELL_ROUGHNESS,
    _define_constant_material,
    _define_rizon_artist_material,
    _define_sharpa_artist_material,
    _preauthor_randomization_inputs,
)

_ROBOTS = Path(".")
_VISION = _ROBOTS / "urdf/rizon4s_sharpa/rizon4s_sharpa_no_spheres"
# Mirrors Rizon-Sharpa's VisualRandomizationNodeCfg.robot_shader_subpaths.
_RANDOMIZED_SHADERS = {
    "Rizon4sArtist": (0.5, 0.0),
    "SharpaArtist": (0.5, 0.0),
    "SharpaShell": (SHARPA_SHELL_ROUGHNESS, SHARPA_SHELL_METALLIC),
    "SharpaPad": (SHARPA_PAD_ROUGHNESS, 0.0),
}


def _assert_randomization_inputs(
    shader: UsdShade.Shader, roughness: float, metallic: float
) -> None:
    assert shader.GetPrim().IsValid(), f"Missing randomized shader: {shader.GetPath()}"
    for name, value in {
        "reflection_roughness_constant": roughness,
        "metallic_constant": metallic,
        "specular_level": 0.5,
    }.items():
        inp = shader.GetInput(name)
        assert inp, f"{shader.GetPath()} is missing {name} before initialization"
        assert inp.GetTypeName() == Sdf.ValueTypeNames.Float
        assert inp.GetAttr().HasAuthoredValueOpinion()
        assert inp.Get() == pytest.approx(value)


@pytest.mark.parametrize("artist", ["Rizon4sArtist", "SharpaArtist"])
def test_material_generation_preauthors_randomization_inputs(artist: str) -> None:
    stage = Usd.Stage.CreateInMemory()
    _define_rizon_artist_material(stage)
    _define_sharpa_artist_material(stage)
    _assert_randomization_inputs(
        UsdShade.Shader(stage.GetPrimAtPath(f"/rizon4s_sharpa/Looks/{artist}/Shader")),
        *_RANDOMIZED_SHADERS[artist],
    )


@pytest.mark.parametrize(
    ("material_path", "diffuse", "metallic", "roughness"),
    [
        (
            SHARPA_SHELL_MATERIAL,
            SHARPA_SHELL_DIFFUSE,
            SHARPA_SHELL_METALLIC,
            SHARPA_SHELL_ROUGHNESS,
        ),
        (SHARPA_PAD_MATERIAL, SHARPA_PAD_DIFFUSE, 0.0, SHARPA_PAD_ROUGHNESS),
    ],
    ids=["shell", "pad"],
)
def test_constant_robot_materials_preauthor_randomization_inputs(
    material_path: str,
    diffuse: tuple[float, float, float],
    metallic: float,
    roughness: float,
) -> None:
    stage = Usd.Stage.CreateInMemory()
    _define_constant_material(
        stage, material_path, diffuse, metallic, roughness, preauthor_randomization=True
    )
    _assert_randomization_inputs(
        UsdShade.Shader(stage.GetPrimAtPath(material_path + "/Shader")), roughness, metallic
    )


def test_preauthoring_preserves_artist_values() -> None:
    stage = Usd.Stage.CreateInMemory()
    shader = UsdShade.Shader.Define(stage, "/Artist/Shader")
    shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.75)
    _preauthor_randomization_inputs(shader)
    _preauthor_randomization_inputs(shader)
    assert shader.GetInput("reflection_roughness_constant").Get() == 0.75
    assert shader.GetInput("metallic_constant").Get() == 0.0
    assert shader.GetInput("specular_level").Get() == 0.5


def test_material_generation_preserves_a_geometry_free_wrist_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fix_rizon4s_sharpa_materials as materials

    donor = Usd.Stage.CreateNew(str(tmp_path / "artist.usda"))
    donor.DefinePrim("/rizon4s_sharpa", "Xform")
    donor.GetRootLayer().Save()
    monkeypatch.setattr(materials, "ARTIST_LAYER", donor.GetRootLayer().identifier)

    stage = Usd.Stage.CreateNew(str(tmp_path / "target.usda"))
    stage.SetDefaultPrim(stage.DefinePrim("/rizon4s_sharpa", "Xform"))
    wrist_path = "/rizon4s_sharpa/wrist_camera_optical_frame"
    UsdPhysics.RigidBodyAPI.Apply(stage.DefinePrim(wrist_path, "Xform"))
    mount_path = "/rizon4s_sharpa/adapter_link/galbot_adapter_camera_mount_visual"
    stage.DefinePrim(mount_path, "Xform")
    stage.GetRootLayer().Save()

    assert (
        materials._patch_target_with_rizon_artist_meshes(stage.GetRootLayer().identifier, tmp_path)
        == 0
    )

    stage.Reload()
    assert stage.GetPrimAtPath(wrist_path).HasAPI(UsdPhysics.RigidBodyAPI)
    assert not stage.GetPrimAtPath("/rizon4s_sharpa/Looks/WristCamera")
    mount_material, _ = UsdShade.MaterialBindingAPI(
        stage.GetPrimAtPath(mount_path)
    ).ComputeBoundMaterial()
    assert mount_material.GetPath() == materials.MOUNT_MATERIAL


@pytest.mark.parametrize(
    "asset",
    [
        _ROBOTS / "USD/rizon4s_sharpa/rizon4s_sharpa.usd",
        *(
            _ROBOTS / f"USD/rizon4s_sharpa/rizon4s_sharpa_{profile}.usd"
            for profile in ("fabric", "physics", "rl", "full")
        ),
        _VISION / "rizon4s_sharpa_no_spheres_generated.usd",
        _VISION / "rizon4s_sharpa_no_spheres_visual_instanceable_generated.usd",
    ],
    ids=["display", "fabric", "physics", "rl", "full", "generated", "instanceable"],
)
def test_shipped_materials_preserve_appearance_and_randomization_inputs(asset: Path) -> None:
    stage = Usd.Stage.Open(str(robot_tree_root("rizon4s_sharpa") / asset))
    assert stage
    mount = UsdShade.Shader(stage.GetPrimAtPath("/rizon4s_sharpa/Looks/PrintedMount/Shader"))
    assert tuple(mount.GetInput("diffuse_color_constant").Get()) == pytest.approx((0.9, 0.9, 0.9))
    for material, (roughness, metallic) in _RANDOMIZED_SHADERS.items():
        _assert_randomization_inputs(
            UsdShade.Shader(stage.GetPrimAtPath(f"/rizon4s_sharpa/Looks/{material}/Shader")),
            roughness,
            metallic,
        )


@pytest.mark.parametrize("normal_primvar", ["primvars:normal", "primvars:normals"])
@pytest.mark.parametrize("normal_count", [2, 3])
def test_artist_restore_replaces_instanced_visuals_without_touching_colliders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    normal_primvar: str,
    normal_count: int,
) -> None:
    import fix_rizon4s_sharpa_materials as materials

    donor = Usd.Stage.CreateNew(str(tmp_path / "artist.usda"))
    source = UsdGeom.Mesh.Define(donor, "/rizon4s_sharpa/base_link/shell")
    source.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    source.CreateFaceVertexCountsAttr([3])
    source.CreateFaceVertexIndicesAttr([0, 1, 2])
    source.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * normal_count)
    source.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    donor.GetRootLayer().Save()
    monkeypatch.setattr(materials, "ARTIST_LAYER", donor.GetRootLayer().identifier)

    stage = Usd.Stage.CreateNew(str(tmp_path / "target.usda"))
    stage.SetDefaultPrim(stage.DefinePrim("/rizon4s_sharpa", "Xform"))
    body = stage.DefinePrim("/rizon4s_sharpa/Geometry/base_link", "Xform")
    UsdPhysics.RigidBodyAPI.Apply(body)
    for name, collision in (("shell", False), ("collision", True)):
        library = stage.DefinePrim(f"/Library/{name}", "Xform")
        mesh = UsdGeom.Mesh.Define(stage, f"/Library/{name}/{name}")
        mesh.CreatePointsAttr([Gf.Vec3f(9, 9, 9)])
        mesh.GetPrim().CreateAttribute(normal_primvar, Sdf.ValueTypeNames.Normal3fArray).Set(
            [Gf.Vec3f(1, 0, 0)]
        )
        if collision:
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        instance = stage.DefinePrim(body.GetPath().AppendChild(name), "Xform")
        instance.GetReferences().AddInternalReference(library.GetPath())
        instance.SetInstanceable(True)
    stage.GetRootLayer().Save()

    warning = nullcontext()
    if normal_count != 3:
        warning = pytest.warns(UserWarning, match="Rebuilding malformed artist normals")
    with warning:
        assert (
            materials._patch_target_with_rizon_artist_meshes(
                stage.GetRootLayer().identifier, tmp_path
            )
            == 1
        )
    stage.Reload()
    restored = stage.GetPrimAtPath(f"{body.GetPath()}/shell/shell")
    assert restored.GetAttribute("points").Get() == source.GetPointsAttr().Get()
    if normal_count == 3:
        assert restored.GetAttribute("normals").Get() == source.GetNormalsAttr().Get()
    else:
        assert restored.GetAttribute("normals").Get() == [Gf.Vec3f(0, 0, 1)] * 3
        assert UsdGeom.Mesh(restored).GetNormalsInterpolation() == UsdGeom.Tokens.vertex
    assert restored.GetAttribute(normal_primvar).Get() is None
    collider = stage.GetPrimAtPath(f"{body.GetPath()}/collision/collision")
    assert collider.IsInstanceProxy()
    assert collider.GetAttribute("points").Get() == [Gf.Vec3f(9, 9, 9)]
