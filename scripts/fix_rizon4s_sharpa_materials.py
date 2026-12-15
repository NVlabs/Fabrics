"""Post-process rizon4s_sharpa USD files after URDF import.

The URDF-to-USD conversion creates a geometry-correct visualization USD, but
the STL-imported Sharpa hand meshes do not carry the UVs or OmniPBR material
needed for the artist texture set. This script:

1. Copies UV-mapped Rizon arm shell and Sharpa hand visual mesh data from
   the checked-in vision USDA into the regenerated visualization USD
2. Copies Rizon and Sharpa texture PNGs next to the visualization USD
3. Authors Rizon4sArtist and SharpaArtist OmniPBR materials with relative
   texture paths
4. Binds Rizon shell and Sharpa hand visual meshes to those texture materials
5. Keeps the printed adapter and the Sharpa parts newer
   than the artist layer on constant-color materials
6. Pre-authors artist shader inputs used by runtime material randomization

Run with:
    python fix_rizon4s_sharpa_materials.py
"""

import os
import shutil
import warnings
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from fabrics_sim.utils.path_utils import writable_models_directory

VISION_DIR = "urdf/rizon4s_sharpa/rizon4s_sharpa_no_spheres"
ARTIST_LAYER = os.path.join(VISION_DIR, "rizon4s_sharpa_artist_layer.usda")
FINAL_USD = "USD/rizon4s_sharpa/rizon4s_sharpa.usd"
SHARPA_TEXTURES = ("t_Sharpa_alb.png", "t_Sharpa_nor.png", "t_Sharpa_orm.png")
RIZON_TEXTURES = (
    "t_Rizon4s_alb.1001.png",
    "t_Rizon4s_alb.1002.png",
    "t_Rizon4s_alb.1003.png",
    "t_Rizon4s_nor.1001.png",
    "t_Rizon4s_nor.1002.png",
    "t_Rizon4s_nor.1003.png",
    "t_Rizon4s_orm.1001.png",
    "t_Rizon4s_orm.1002.png",
    "t_Rizon4s_orm.1003.png",
    "t_Rizon4s_EmissiveMask.1001.png",
    "t_Rizon4s_EmissiveMask.1002.png",
)


SHARPA_ARTIST_MATERIAL = "/rizon4s_sharpa/Looks/SharpaArtist"
RIZON_ARTIST_MATERIAL = "/rizon4s_sharpa/Looks/Rizon4sArtist"
MOUNT_MATERIAL = "/rizon4s_sharpa/Looks/PrintedMount"
SHARPA_SHELL_MATERIAL = "/rizon4s_sharpa/Looks/SharpaShell"
SHARPA_PAD_MATERIAL = "/rizon4s_sharpa/Looks/SharpaPad"

# Visual prims that get a constant material instead of artist geometry.
MOUNT_VISUALS = ("galbot_adapter_camera_mount_visual",)
# Sharpa visuals whose artist donor still exists but describes the previous
# hand revision (up to 18 mm off the current shell): the donor is ignored and
# the URDF geometry kept. Visuals with no donor at all (wrist B, the HB1
# fingertips) need no listing; they are detected as missing and treated the
# same way, on the constant Sharpa-colored shell material.
SHARPA_STALE_ARTIST_DONORS = ("right_hand_C_MC_visual", "right_pinky_MC_visual")
# The hardware hand is one brushed-metal finish from wrist to fingertip, so
# the parts without artist geometry take a constant material matched to the
# artist texture set: linear RGB of the t_Sharpa_alb.png mean (sRGB 188 191
# 193) with the ORM texture's median metallic and roughness.
SHARPA_SHELL_DIFFUSE = (0.5057, 0.5206, 0.5321)
SHARPA_SHELL_METALLIC = 0.9
SHARPA_SHELL_ROUGHNESS = 0.41
# The fingertip elastomer pads are a matte grey rubber, not metal.
SHARPA_PAD_DIFFUSE = (0.22, 0.22, 0.22)
SHARPA_PAD_ROUGHNESS = 0.9
# The new wrist adapter prints are Jade White (Bambu PLA Basic 10100).
# Approximate with a mildly off-white neutral linear albedo; Bambu's nominal
# swatch is #FFFFFF, not a measured physical reflectance.
MOUNT_DIFFUSE = (0.9, 0.9, 0.9)
STATUS_RING_MATERIAL = "/rizon4s_sharpa/Looks/RizonStatusRing"

# The Rizon4s lights its joint status rings; on hardware they read as a
# saturated cyan band at every joint. ring.mtl carries no emission because it
# describes the unlit moulding, so a policy trained without it meets seven
# bright landmarks at deploy that have no counterpart in its training images.
STATUS_RING_EMISSIVE_COLOR = (0.2, 0.85, 1.0)
STATUS_RING_EMISSIVE_INTENSITY = 2000.0
# sRGB 0.969921 from ring.mtl, converted to linear as the importer does.
STATUS_RING_DIFFUSE = 0.93293417

MESH_ATTRS_TO_COPY = (
    "points",
    "faceVertexCounts",
    "faceVertexIndices",
    "normals",
    "primvars:st",
    "primvars:st:indices",
    "extent",
)

ATTR_METADATA_TO_COPY = (
    "interpolation",
    "elementSize",
)


def _copy_attr(src_prim, dst_prim, name):
    src_attr = src_prim.GetAttribute(name)
    if not src_attr or not src_attr.HasValue():
        return False

    dst_attr = dst_prim.GetAttribute(name)
    if not dst_attr:
        dst_attr = dst_prim.CreateAttribute(
            name,
            src_attr.GetTypeName(),
            src_attr.IsCustom(),
            src_attr.GetVariability(),
        )

    dst_attr.Set(src_attr.Get())
    for key in ATTR_METADATA_TO_COPY:
        value = src_attr.GetMetadata(key)
        if value is not None:
            dst_attr.SetMetadata(key, value)
    return True


def _rebuild_vertex_normals(mesh: UsdGeom.Mesh) -> None:
    """Derive area-weighted normals without changing polygon topology or UVs."""
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    starts = np.concatenate(([0], np.cumsum(counts[:-1])))
    next_indices = np.roll(indices, -1)
    next_indices[starts + counts - 1] = indices[starts]
    face_vectors = np.add.reduceat(np.cross(points[indices], points[next_indices]), starts)
    normals = np.zeros_like(points)
    np.add.at(normals, indices, np.repeat(face_vectors, counts, axis=0))
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    # Unused or degenerate vertices have no defined surface normal.
    np.divide(normals, lengths, out=normals, where=lengths > 0)
    if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        normals *= -1
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)


def _copy_mesh_geometry(src_prim: Usd.Prim, dst_prim: Usd.Prim) -> None:
    """Replace a target mesh's geometry with the donor's.

    Importer normal primvars describe the original topology and can shadow the
    donor's plain ``normals``. Block both importer spellings and their indices
    when replacing the geometry. An omitted donor normal array also blocks
    imported plain normals, including weaker referenced opinions.
    """
    for attr_name in MESH_ATTRS_TO_COPY:
        _copy_attr(src_prim, dst_prim, attr_name)
    source_mesh = UsdGeom.Mesh(src_prim)
    normals = source_mesh.GetNormalsAttr().Get()
    if normals is None:
        UsdGeom.Mesh(dst_prim).GetNormalsAttr().Block()
    else:
        expected_counts = {
            "constant": 1,
            "uniform": len(source_mesh.GetFaceVertexCountsAttr().Get()),
            "vertex": len(source_mesh.GetPointsAttr().Get()),
            "varying": len(source_mesh.GetPointsAttr().Get()),
            "faceVarying": len(source_mesh.GetFaceVertexIndicesAttr().Get()),
        }
        expected_count = expected_counts[source_mesh.GetNormalsInterpolation()]
        if len(normals) != expected_count:
            warnings.warn(
                f"Rebuilding malformed artist normals on {src_prim.GetPath()}: "
                f"{len(normals)} values for {expected_count} elements. "
                "Deriving vertex normals from the restored mesh topology.",
                stacklevel=2,
            )
            _rebuild_vertex_normals(UsdGeom.Mesh(dst_prim))
    for stale_name in (
        "primvars:normal",
        "primvars:normal:indices",
        "primvars:normals",
        "primvars:normals:indices",
    ):
        if dst_prim.GetAttribute(stale_name):
            dst_prim.GetAttribute(stale_name).Block()


def _make_visual_meshes_editable(stage: Usd.Stage) -> None:
    """Allow artist overrides on visual instances, preserving collision instances.

    Geometry replacement needs child opinions that USD forbids on instance
    proxies. Keep the original package references and disable instancing only
    on rendered mesh wrappers that need those per-robot overrides.
    """
    from pxr import UsdGeom, UsdPhysics

    for prim in list(stage.Traverse()):
        if not prim.IsInstance():
            continue
        meshes = [
            child
            for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
            if child.IsA(UsdGeom.Mesh)
        ]
        if meshes and not any(child.HasAPI(UsdPhysics.CollisionAPI) for child in meshes):
            prim.SetInstanceable(False)


def _collect_artist_layer_meshes(stage, want):
    """Collect donor meshes from the artist layer, keyed (link, visual)."""
    meshes = {}
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh":
            continue
        link_name = prim.GetParent().GetName()
        visual_name = prim.GetName()
        if want(link_name, visual_name):
            meshes[(link_name, visual_name)] = prim
    return meshes


def _is_rizon_link(name):
    return name == "base_link" or (name.startswith("link") and name[4:].isdigit())


def _nested_mesh_key(prim):
    """Key for the Isaac >= 6.0 nested layout: <link>/<visual_scope>/<mesh>."""
    scope = prim.GetParent()
    link = scope.GetParent()
    if not scope or not link:
        return None
    return link.GetName(), scope.GetName()


def _collect_nested_meshes(stage, want):
    """want(link_name, scope_name) -> bool filters the keys to keep."""
    from pxr import UsdPhysics

    meshes = {}
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh" or prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        key = _nested_mesh_key(prim)
        if key is not None and want(*key):
            meshes[key] = prim
    return meshes


def _sharpa_mesh_key(prim_path):
    parts = prim_path.strip("/").split("/")
    if "visuals" not in parts:
        return None
    visual_idx = parts.index("visuals")
    if visual_idx == 0 or visual_idx + 1 >= len(parts):
        return None

    link_name = parts[visual_idx - 1]
    visual_name = parts[visual_idx + 1]
    if not link_name.startswith("right_"):
        return None
    return link_name, visual_name


def _collect_sharpa_meshes(stage):
    meshes = {}
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh":
            continue
        key = _sharpa_mesh_key(str(prim.GetPath()))
        if key is not None:
            meshes[key] = prim
    return meshes


def _rizon_shell_mesh_key(prim_path):
    parts = prim_path.strip("/").split("/")
    if "visuals" not in parts:
        return None
    visual_idx = parts.index("visuals")
    if visual_idx == 0 or visual_idx + 1 >= len(parts):
        return None

    link_name = parts[visual_idx - 1]
    visual_name = parts[visual_idx + 1]
    if visual_name != "shell":
        return None
    if link_name == "base_link" or (link_name.startswith("link") and link_name[4:].isdigit()):
        return link_name, visual_name
    return None


def _collect_rizon_shell_meshes(stage):
    meshes = {}
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh":
            continue
        key = _rizon_shell_mesh_key(str(prim.GetPath()))
        if key is not None:
            meshes[key] = prim
    return meshes


def _copy_textures(target_usd, models_dir: Path):
    source_dir = str(models_dir / VISION_DIR / "textures")
    target_dir = os.path.join(os.path.dirname(target_usd), "textures")
    os.makedirs(target_dir, exist_ok=True)
    if os.path.samefile(target_dir, source_dir):
        # Target lives next to the donor: textures are already in place.
        return 0
    copied = 0
    for texture in SHARPA_TEXTURES + RIZON_TEXTURES:
        src = os.path.join(source_dir, texture)
        dst = os.path.join(target_dir, texture)
        if not os.path.exists(src):
            raise FileNotFoundError(f"Missing texture: {src}")
        shutil.copy2(src, dst)
        copied += 1
    return copied


def _preauthor_randomization_inputs(shader: UsdShade.Shader) -> None:
    # Creating missing inputs after renderer initialization can trigger large
    # GPU memory growth with UJITSO. Use OmniPBR's own defaults so authoring them
    # in the asset preserves its appearance; runtime can still edit the values.
    for name, default in (
        ("reflection_roughness_constant", 0.5),
        ("metallic_constant", 0.0),
        ("specular_level", 0.5),
    ):
        if not shader.GetInput(name):
            shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(default)


def _define_sharpa_artist_material(stage, material_path=SHARPA_ARTIST_MATERIAL):
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path + "/Shader")
    _preauthor_randomization_inputs(shader)
    shader_prim = shader.GetPrim()

    shader_prim.CreateAttribute(
        "info:implementationSource",
        Sdf.ValueTypeNames.Token,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set("sourceAsset")
    shader_prim.CreateAttribute(
        "info:mdl:sourceAsset",
        Sdf.ValueTypeNames.Asset,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set(Sdf.AssetPath("OmniPBR.mdl"))
    shader_prim.CreateAttribute(
        "info:mdl:sourceAsset:subIdentifier",
        Sdf.ValueTypeNames.Token,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set("OmniPBR")

    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(1.0, 1.0, 1.0)
    )
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("./textures/t_Sharpa_alb.png")
    )
    shader.CreateInput("enable_ORM_texture", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("metallic_texture_influence", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("./textures/t_Sharpa_nor.png")
    )
    shader.CreateInput("ORM_texture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("./textures/t_Sharpa_orm.png")
    )
    shader.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(1.0)

    shader_out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader_out)
    return material


def _define_rizon_artist_material(stage):
    material = UsdShade.Material.Define(stage, RIZON_ARTIST_MATERIAL)
    shader = UsdShade.Shader.Define(stage, RIZON_ARTIST_MATERIAL + "/Shader")
    _preauthor_randomization_inputs(shader)
    shader_prim = shader.GetPrim()

    shader_prim.CreateAttribute(
        "info:implementationSource",
        Sdf.ValueTypeNames.Token,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set("sourceAsset")
    shader_prim.CreateAttribute(
        "info:mdl:sourceAsset",
        Sdf.ValueTypeNames.Asset,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set(Sdf.AssetPath("OmniPBR.mdl"))
    shader_prim.CreateAttribute(
        "info:mdl:sourceAsset:subIdentifier",
        Sdf.ValueTypeNames.Token,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set("OmniPBR")

    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.098, 0.098, 0.098)
    )
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("./textures/t_Rizon4s_alb.<UDIM>.png")
    )
    shader.CreateInput("emissive_mask_texture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("./textures/t_Rizon4s_EmissiveMask.<UDIM>.png")
    )
    shader.CreateInput("enable_ORM_texture", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("metallic_texture_influence", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("./textures/t_Rizon4s_nor.<UDIM>.png")
    )
    shader.CreateInput("ORM_texture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("./textures/t_Rizon4s_orm.<UDIM>.png")
    )
    shader.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(1.0)

    shader_out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader_out)
    return material


def _define_status_ring_material(stage):
    """Emissive material for the Rizon joint status rings."""
    material = UsdShade.Material.Define(stage, STATUS_RING_MATERIAL)
    shader = UsdShade.Shader.Define(stage, STATUS_RING_MATERIAL + "/Shader")
    shader_prim = shader.GetPrim()

    shader_prim.CreateAttribute(
        "info:implementationSource",
        Sdf.ValueTypeNames.Token,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set("sourceAsset")
    shader_prim.CreateAttribute(
        "info:mdl:sourceAsset",
        Sdf.ValueTypeNames.Asset,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set(Sdf.AssetPath("OmniPBR.mdl"))
    shader_prim.CreateAttribute(
        "info:mdl:sourceAsset:subIdentifier",
        Sdf.ValueTypeNames.Token,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set("OmniPBR")

    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(STATUS_RING_DIFFUSE, STATUS_RING_DIFFUSE, STATUS_RING_DIFFUSE)
    )
    shader.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*STATUS_RING_EMISSIVE_COLOR)
    )
    shader.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(
        STATUS_RING_EMISSIVE_INTENSITY
    )

    shader_out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader_out)
    return material


def _define_constant_material(
    stage, material_path, diffuse, metallic, roughness, *, preauthor_randomization=False
):
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path + "/Shader")
    shader_prim = shader.GetPrim()

    shader_prim.CreateAttribute(
        "info:implementationSource",
        Sdf.ValueTypeNames.Token,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set("sourceAsset")
    shader_prim.CreateAttribute(
        "info:mdl:sourceAsset",
        Sdf.ValueTypeNames.Asset,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set(Sdf.AssetPath("OmniPBR.mdl"))
    shader_prim.CreateAttribute(
        "info:mdl:sourceAsset:subIdentifier",
        Sdf.ValueTypeNames.Token,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set("OmniPBR")

    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))
    shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(roughness)
    if preauthor_randomization:
        _preauthor_randomization_inputs(shader)
    shader.CreateInput("enable_ORM_texture", Sdf.ValueTypeNames.Bool).Set(False)
    shader.CreateInput("metallic_texture_influence", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(0.0)

    shader_out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader_out)
    return material


def _patch_target_with_sharpa_artist_meshes(target_usd, models_dir: Path):
    if not (models_dir / ARTIST_LAYER).exists():
        raise FileNotFoundError(f"Missing artist layer: {ARTIST_LAYER}")
    if not os.path.exists(target_usd):
        raise FileNotFoundError(f"Missing target USD: {target_usd}")

    source_stage = Usd.Stage.Open(str(models_dir / ARTIST_LAYER))
    target_stage = Usd.Stage.Open(target_usd)
    if source_stage is None:
        raise RuntimeError(f"Could not open artist layer: {ARTIST_LAYER}")
    if target_stage is None:
        raise RuntimeError(f"Could not open target USD: {target_usd}")

    _make_visual_meshes_editable(target_stage)

    source_meshes = _collect_artist_layer_meshes(
        source_stage, lambda link, scope: link.startswith("right_")
    )
    target_meshes = _collect_sharpa_meshes(target_stage)
    if not target_meshes:
        target_meshes = _collect_nested_meshes(
            target_stage,
            lambda link, scope: link.startswith("right_"),
        )
    material = _define_sharpa_artist_material(target_stage)

    shell_material = _define_constant_material(
        target_stage,
        SHARPA_SHELL_MATERIAL,
        SHARPA_SHELL_DIFFUSE,
        SHARPA_SHELL_METALLIC,
        SHARPA_SHELL_ROUGHNESS,
        preauthor_randomization=True,
    )
    pad_material = _define_constant_material(
        target_stage,
        SHARPA_PAD_MATERIAL,
        SHARPA_PAD_DIFFUSE,
        0.0,
        SHARPA_PAD_ROUGHNESS,
        preauthor_randomization=True,
    )

    patched = 0
    kept = []
    for key, target_mesh in sorted(target_meshes.items()):
        source_mesh = None if key[1] in SHARPA_STALE_ARTIST_DONORS else source_meshes.get(key)
        if source_mesh is None:
            kept.append(key)
            bound_material = pad_material if "elastomer" in key[0] else shell_material
        else:
            _copy_mesh_geometry(source_mesh, target_mesh)
            bound_material = material
            patched += 1

        for prim in (target_mesh.GetParent(), target_mesh):
            if prim and prim.IsValid():
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    bound_material, UsdShade.Tokens.strongerThanDescendants
                )

    print(f"  Kept {len(kept)} Sharpa visuals on the constant shell material (no current donor)")

    target_stage.GetRootLayer().Save()
    return patched


def _patch_target_with_rizon_artist_meshes(target_usd, models_dir: Path):
    if not (models_dir / ARTIST_LAYER).exists():
        raise FileNotFoundError(f"Missing artist layer: {ARTIST_LAYER}")
    if not os.path.exists(target_usd):
        raise FileNotFoundError(f"Missing target USD: {target_usd}")

    source_stage = Usd.Stage.Open(str(models_dir / ARTIST_LAYER))
    target_stage = Usd.Stage.Open(target_usd)
    if source_stage is None:
        raise RuntimeError(f"Could not open artist layer: {ARTIST_LAYER}")
    if target_stage is None:
        raise RuntimeError(f"Could not open target USD: {target_usd}")

    _make_visual_meshes_editable(target_stage)

    source_meshes = _collect_artist_layer_meshes(
        source_stage, lambda link, scope: _is_rizon_link(link) and scope == "shell"
    )
    target_meshes = _collect_rizon_shell_meshes(target_stage)
    if not target_meshes:
        target_meshes = _collect_nested_meshes(
            target_stage, lambda link, scope: _is_rizon_link(link) and scope == "shell"
        )
    rizon_material = _define_rizon_artist_material(target_stage)
    mount_material = _define_constant_material(
        target_stage, MOUNT_MATERIAL, MOUNT_DIFFUSE, 0.0, 0.7
    )

    patched = 0
    missing = []
    for key, target_mesh in sorted(target_meshes.items()):
        source_mesh = source_meshes.get(key)
        if source_mesh is None:
            missing.append(key)
            continue
        _copy_mesh_geometry(source_mesh, target_mesh)

        for prim in (target_mesh.GetParent(), target_mesh):
            if prim and prim.IsValid():
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    rizon_material, UsdShade.Tokens.strongerThanDescendants
                )
        patched += 1

    # Recreate donor shells the importer failed to emit (e.g. a mesh whose
    # normals it rejects): copy the donor mesh and its link-relative transform.
    created = 0
    for key, source_mesh in sorted(source_meshes.items()):
        link_name, scope_name = key
        if key in target_meshes:
            continue
        link_prim = _find_body_prim(target_stage, link_name)
        if link_prim is None:
            continue
        target_mesh = _create_mesh_from_donor(
            target_stage, link_prim, scope_name, source_mesh, source_stage
        )
        for prim in (target_mesh.GetParent(), target_mesh):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                rizon_material, UsdShade.Tokens.strongerThanDescendants
            )
        print(f"  created missing shell for {link_name} from donor")
        created += 1
    patched += created

    for prim in list(target_stage.Traverse()):
        if prim.GetName() not in MOUNT_VISUALS:
            continue
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            mount_material, UsdShade.Tokens.strongerThanDescendants
        )

    ring_material = _define_status_ring_material(target_stage)
    rings = 0
    for prim in list(target_stage.Traverse()):
        # <rizon link>/ring/ring: the mesh sits under a scope of the same name.
        if prim.GetTypeName() != "Mesh" or prim.GetName() != "ring":
            continue
        scope = prim.GetParent()
        if scope.GetName() != "ring" or not _is_rizon_link(scope.GetParent().GetName()):
            continue
        for target in (scope, prim):
            UsdShade.MaterialBindingAPI.Apply(target).Bind(
                ring_material, UsdShade.Tokens.strongerThanDescendants
            )
        rings += 1
    print(f"Bound {rings} Rizon joint status rings to the emissive ring material")

    if missing:
        print(f"  WARNING: missing {len(missing)} source Rizon meshes: {missing}")

    target_stage.GetRootLayer().Save()
    return patched


def _find_body_prim(stage, link_name):
    from pxr import UsdPhysics

    for prim in stage.Traverse():
        if prim.GetName() == link_name and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return prim
    return None


def _create_mesh_from_donor(target_stage, link_prim, scope_name, source_mesh, source_stage):
    """Define <link>/<scope>/mesh in the target from the donor mesh.

    The donor authors geometry in its link frame; carry the donor's
    link-to-mesh transform over as a single matrix op on the new scope.
    """
    from pxr import UsdGeom

    rel = UsdGeom.Xformable(source_mesh).GetLocalTransformation()

    scope_path = link_prim.GetPath().AppendChild(scope_name)
    scope = UsdGeom.Xform.Define(target_stage, scope_path)
    scope.MakeMatrixXform().Set(rel)
    mesh = UsdGeom.Mesh.Define(target_stage, scope_path.AppendChild(scope_name))
    _copy_mesh_geometry(source_mesh, mesh.GetPrim())
    return mesh.GetPrim()


def fix_usd(usd_path):
    if not os.path.exists(usd_path):
        print(f"SKIP (not found): {usd_path}")
        return

    stage = Usd.Stage.Open(usd_path)
    print(f"\nProcessing: {usd_path}")

    # Find the editable layer (visuals sublayer where bindings are defined)
    edit_layer = None
    for layer in stage.GetLayerStack():
        if "visuals" in layer.identifier:
            edit_layer = layer
            break
    if edit_layer is None:
        edit_layer = stage.GetRootLayer()
    stage.SetEditTarget(Usd.EditTarget(edit_layer))
    print(f"  Edit target: {edit_layer.identifier}")

    fixed_api = 0
    # Apply MaterialBindingAPI to prims that have bindings but lack the schema.
    for prim in stage.Traverse():
        rel = prim.GetRelationship("material:binding")
        if rel and rel.GetTargets() and not prim.HasAPI(UsdShade.MaterialBindingAPI):
            UsdShade.MaterialBindingAPI.Apply(prim)
            fixed_api += 1

    print(f"  Applied MaterialBindingAPI to {fixed_api} prims")

    stage.GetRootLayer().Save()
    edit_layer.Save()
    print("  Saved.")


def apply(target_usd, models_dir: Path):
    copied = _copy_textures(target_usd, models_dir)
    if copied:
        print(f"Copied {copied} texture files next to {target_usd}")
    else:
        print("Textures already in place next to the target")
    fix_usd(target_usd)
    patched = _patch_target_with_rizon_artist_meshes(target_usd, models_dir)
    print(f"Patched {patched} Rizon visual shell meshes with UV artist geometry/material")
    patched = _patch_target_with_sharpa_artist_meshes(target_usd, models_dir)
    print(f"Patched {patched} Sharpa visual meshes with UV artist geometry/material")
    print("\nDone. Verify visually in Isaac Sim before committing the USD.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--usd", default=FINAL_USD, help="Target USD to texture (default: the display asset)."
    )
    parser.add_argument("--models-dir", type=writable_models_directory, required=True)
    args = parser.parse_args()
    apply(str(args.models_dir / args.usd), args.models_dir)
