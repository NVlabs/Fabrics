"""Ordered fabric collision geometry authored in USD."""

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pxr import Usd


def read_collision_spheres(stage: "Usd.Stage") -> dict[str, float]:
    """Read the explicit sphere set, retaining its public runtime order."""
    from pxr import UsdGeom

    root = stage.GetDefaultPrim()
    relationship = root.GetRelationship("fabrics:collisionSpheres") if root else None
    if not relationship or not relationship.GetTargets():
        raise ValueError("USD needs a nonempty fabrics:collisionSpheres relationship")
    spheres = {}
    for path in relationship.GetTargets():
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdGeom.Sphere):
            raise ValueError(f"Collision sphere target is not a Sphere: {path}")
        frame = prim.GetAttribute("fabrics:collisionFrame").Get()
        radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
        if not frame or frame in spheres:
            raise ValueError(f"Missing or duplicate collision sphere frame: {frame!r}")
        if radius is None or not math.isfinite(radius) or radius <= 0:
            raise ValueError(f"Collision sphere {frame!r} needs a positive finite radius")
        spheres[frame] = float(radius)
    return spheres


def write_collision_sphere_source(filename: str, spheres: dict[str, float]) -> None:
    """Write the geometry-generation input without a runtime YAML duplicate."""
    from pxr import Sdf, Usd, UsdGeom

    if not spheres:
        raise ValueError("Collision sphere set must not be empty")
    for frame, radius in spheres.items():
        if not Sdf.Path.IsValidIdentifier(frame) or not math.isfinite(radius) or radius <= 0:
            raise ValueError(f"Invalid collision sphere frame/radius: {frame!r}={radius}")
    layer = Sdf.Layer.FindOrOpen(filename) or Sdf.Layer.CreateNew(filename)
    layer.Clear()
    stage = Usd.Stage.Open(layer)
    root = UsdGeom.Scope.Define(stage, "/CollisionSpheres").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    targets = []
    for frame, radius in spheres.items():
        prim = UsdGeom.Sphere.Define(stage, root.GetPath().AppendChild(frame))
        prim.CreateRadiusAttr(radius)
        prim.GetPrim().CreateAttribute("fabrics:collisionFrame", Sdf.ValueTypeNames.Token).Set(
            frame
        )
        targets.append(prim.GetPath())
    root.CreateRelationship("fabrics:collisionSpheres").SetTargets(targets)
    read_collision_spheres(stage)
    layer.Save()
