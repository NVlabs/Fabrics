"""Build the Droid appearance delta: the stock Franka look on the arm, a black Robotiq 2F-85.

The URDF import authors the Droid's STL visuals without a material, so a renderer draws the
whole robot in its default grey. This delta restores the stock Franka materials the import
drops and gives the gripper a material:

  droid_appearance_delta.usda, over droid_robotiq.usd:
    panda_link0..panda_link7: the link's own STL visual instance turns invisible and a
      colored_visual prim references the matching link geometry of franka_colored_arm.usd,
      Isaac Sim's FrankaRobotics/FrankaPanda asset flattened, whose GeomSubsets bind the stock
      OmniPBR materials (PlasticWhite, PlasticGray, Aluminum, the rubber accents).
    /droid/Looks/RobotiqBlack bound on the gripper's base link for the whole gripper subtree.
    /droid/Looks/FrankaWhite bound on the robot's base link, the fallback for every visual the
      graft leaves in place (the Droid mount).

Only visuals change: the collision instances, joints and physics opinions stay the base's, and
the grafted meshes drop the collision and mass schemas they carry in the stock asset. The
visual meshes are instance proxies of the importer's payload package, which no layer can
override directly, so visibility and bindings are authored on the chain's Xforms and instance
roots and reach the proxies through inheritance. The two added shaders carry the roughness,
metallic and specular inputs a student's material randomization edits at runtime.

Every Droid and Droid FR3 profile composes the delta directly above its base
(build_physics_delta.py, build_profiles.py and build_droid_fr3_plant_delta.py).
"""

import argparse

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from fabrics_sim.utils.path_utils import writable_models_directory

BASE_NAME = "droid_robotiq.usd"
DELTA_NAME = "droid_appearance_delta.usda"
# Isaac Sim's FrankaRobotics/FrankaPanda asset, flattened: /panda/panda_link<n>/geometry holds
# each link's mesh with its GeomSubsets and materials.
COLORED_ARM_NAME = "franka_colored_arm.usd"
DEFAULT_PRIM = "droid"

ROBOT_ROOT_LINK = "base_link"
GRIPPER_ROOT_LINK = "robotiq_base_link"
# The stock asset has geometry for these links. panda_link8 is a bare frame in both robots.
GRAFTED_LINKS = tuple(f"panda_link{n}" for n in range(8))
GRAFT_PRIM_NAME = "colored_visual"
ARM_MATERIAL = f"/{DEFAULT_PRIM}/Looks/FrankaWhite"
GRIPPER_MATERIAL = f"/{DEFAULT_PRIM}/Looks/RobotiqBlack"

# OmniPBR inputs. The fallback follows the PlasticWhite of the stock asset, the gripper the
# near-black of the real 2F-85.
_MATERIALS = {
    ARM_MATERIAL: {"diffuse": (0.7, 0.7, 0.7), "roughness": 0.18, "metallic": 0.0, "specular": 0.5},
    GRIPPER_MATERIAL: {
        "diffuse": (0.02, 0.02, 0.02),
        "roughness": 0.3,
        "metallic": 0.0,
        "specular": 0.5,
    },
}


def _stamp_up_axis(layer):
    layer.pseudoRoot.SetInfo("upAxis", "Z")
    layer.pseudoRoot.SetInfo("metersPerUnit", 1.0)


def _define_omnipbr_material(stage, material_path, diffuse, roughness, metallic, specular):
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path + "/Shader")
    shader_prim = shader.GetPrim()
    for name, value_type, value in (
        ("info:implementationSource", Sdf.ValueTypeNames.Token, "sourceAsset"),
        ("info:mdl:sourceAsset", Sdf.ValueTypeNames.Asset, Sdf.AssetPath("OmniPBR.mdl")),
        ("info:mdl:sourceAsset:subIdentifier", Sdf.ValueTypeNames.Token, "OmniPBR"),
    ):
        shader_prim.CreateAttribute(
            name, value_type, custom=False, variability=Sdf.VariabilityUniform
        ).Set(value)
    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))
    shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(specular)
    material.CreateSurfaceOutput("mdl").ConnectToSource(
        shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    )
    return material


def _link_xforms(base_stage):
    """The Geometry Xform of every link by name, refusing names that repeat."""
    geometry = base_stage.GetPrimAtPath(f"/{DEFAULT_PRIM}/Geometry")
    if not geometry:
        raise ValueError(f"{BASE_NAME}: no /{DEFAULT_PRIM}/Geometry scope")
    xforms = {}
    for prim in Usd.PrimRange(geometry):
        if prim.IsInstance() or not prim.IsA(UsdGeom.Xform):
            continue
        if prim.GetName() in xforms:
            raise ValueError(f"{BASE_NAME}: more than one Geometry Xform named {prim.GetName()}")
        xforms[prim.GetName()] = prim
    return xforms


def _visual_instance(link):
    """The link's instance prim whose meshes render, as opposed to the collision instance."""
    visuals = []
    for child in link.GetChildren():
        if not child.IsInstance():
            continue
        meshes = [
            prim
            for prim in Usd.PrimRange(child, Usd.TraverseInstanceProxies())
            if prim.IsA(UsdGeom.Mesh)
        ]
        if meshes and not any(mesh.HasAPI(UsdPhysics.CollisionAPI) for mesh in meshes):
            visuals.append(child)
    if len(visuals) != 1:
        raise ValueError(f"{BASE_NAME}: {link.GetPath()} has {len(visuals)} visual instances")
    return visuals[0]


def _as_overrides(layer, defined_paths):
    """Turn every prim spec into an over except the prims the delta defines itself.

    Defining a prim promotes its undefined ancestors to defs. The delta only overrides the
    robot the base defines, so the chain above the Looks scope and the grafts goes back to over.
    """

    def visit(spec):
        if spec.path not in defined_paths and not any(
            spec.path.HasPrefix(path) for path in defined_paths
        ):
            spec.specifier = Sdf.SpecifierOver
        for child in spec.nameChildren:
            visit(child)

    for root in layer.rootPrims:
        visit(root)


def build(base_stage, layer):
    """Author the appearance delta into layer, over the links of base_stage."""
    xforms = _link_xforms(base_stage)
    stage = Usd.Stage.Open(layer)
    defined = [Sdf.Path(f"/{DEFAULT_PRIM}/Looks")]
    UsdGeom.Scope.Define(stage, defined[0])
    materials = {
        path: _define_omnipbr_material(
            stage, path, spec["diffuse"], spec["roughness"], spec["metallic"], spec["specular"]
        )
        for path, spec in _MATERIALS.items()
    }
    for link, material in ((ROBOT_ROOT_LINK, ARM_MATERIAL), (GRIPPER_ROOT_LINK, GRIPPER_MATERIAL)):
        prim = stage.OverridePrim(xforms[link].GetPath())
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[material])
    for name in GRAFTED_LINKS:
        link = xforms[name]
        visual = stage.OverridePrim(_visual_instance(link).GetPath())
        UsdGeom.Imageable(visual).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        graft_path = link.GetPath().AppendChild(GRAFT_PRIM_NAME)
        stage.DefinePrim(graft_path).GetReferences().AddReference(
            f"./{COLORED_ARM_NAME}", f"/panda/{name}/geometry"
        )
        # The stock mesh doubles as the Franka's collider and mass carrier. Here it is a visual
        # only: the Droid keeps its own collision instances and the base's inertials.
        mesh = stage.OverridePrim(graft_path.AppendChild(name))
        for api in (UsdPhysics.MeshCollisionAPI, UsdPhysics.CollisionAPI, UsdPhysics.MassAPI):
            mesh.RemoveAPI(api)
        defined.append(graft_path)
    _as_overrides(layer, defined)
    layer.defaultPrim = DEFAULT_PRIM
    _stamp_up_axis(layer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=writable_models_directory, required=True)
    args = parser.parse_args()
    usd_dir = args.models_dir / "USD" / "droid_sim"
    base = usd_dir / BASE_NAME
    delta = usd_dir / DELTA_NAME
    for path in (base, usd_dir / COLORED_ARM_NAME):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    base_stage = Usd.Stage.Open(str(base))
    if delta.exists():
        delta.unlink()
    layer = Sdf.Layer.CreateNew(str(delta))
    build(base_stage, layer)
    layer.Save()
    print(
        f"wrote {delta}: {COLORED_ARM_NAME} grafted on {len(GRAFTED_LINKS)} "
        f"links, {GRIPPER_MATERIAL} on {GRIPPER_ROOT_LINK}, {ARM_MATERIAL} on {ROBOT_ROOT_LINK}"
    )


if __name__ == "__main__":
    main()
