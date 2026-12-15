"""Flatten the imported articulation so rigid bodies are direct children of the robot.

Isaac Sim's URDF importer nests rigid bodies along the kinematic chain under a
``Geometry`` scope, so a link ends up at
``/<robot>/Geometry/base_link/link1/.../link7``. Consumers address robot
bodies as direct children of the robot prim — Isaac Lab contact sensors build
their prim path as ``<robot_prim>/<body_name>`` — and every other robot asset in
the workspace is laid out that way. Nested bodies make those paths resolve to
nothing, which is silent: the sensor simply never matches.

This rewrites the hierarchy to ``/<robot>/<link>`` while preserving world
poses, joint wiring, and every authored attribute, so the generated asset is a
drop-in for the layout consumers already expect.
"""

import argparse

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


def _root_relative_transform(prim: Usd.Prim, root: Usd.Prim) -> Gf.Matrix4d:
    """Pose of ``prim`` expressed in ``root``'s frame."""
    time = Usd.TimeCode.Default()
    prim_to_world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time)
    root_to_world = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(time)
    return prim_to_world * root_to_world.GetInverse()


def remap_target(target: Sdf.Path, path_map: dict[Sdf.Path, Sdf.Path]) -> Sdf.Path:
    """Follow a relationship target through the move, by prefix.

    A target addressing something *inside* a body travels with that body, so an
    exact-path lookup is not enough. Sdf.CopySpec translates such targets only
    when the relationship holding them is itself inside the copied subtree; one
    pointing in from outside would otherwise be left aimed at a path the move
    has already deleted.
    """
    # Longest prefix wins: bodies nest, so a target under a child body matches
    # its parent's path too, and rewriting by the parent would bury it under
    # the parent's new home instead of the child's.
    match = max(
        (old_path for old_path in path_map if target.HasPrefix(old_path)),
        key=lambda old_path: old_path.pathElementCount,
        default=None,
    )
    if match is None:
        return target
    return target.ReplacePrefix(match, path_map[match])


def disambiguate_body_descendant_names(
    stage: Usd.Stage,
    body_paths: list[Sdf.Path],
) -> int:
    """Rename descendants that shadow their rigid body's name.

    PhysX tensor views interpret a rigid-body path as a leaf-name pattern. A
    prim with the same leaf name is therefore treated as another candidate
    body, even though it has no rigid-body API. The URDF importer creates this
    repeated-name hierarchy whenever a link's mesh file is named after the link
    (a scope per mesh, and the mesh inside it, both carrying the file stem), so
    make those descendants unambiguous after flattening: a subtree carrying
    collision geometry becomes ``<name>_collision``, a purely visual one
    ``<name>_visual``.

    Args:
        stage: USD stage containing the flattened robot.
        body_paths: Paths of the flattened rigid bodies.

    Returns:
        The number of renamed descendants.

    Raises:
        RuntimeError: If a shadowing descendant's subtree holds no geometry at
            all or the descendant cannot be renamed.
    """
    renames: list[tuple[Sdf.Path, Sdf.Path]] = []
    for body_path in body_paths:
        body = stage.GetPrimAtPath(body_path)
        for descendant in Usd.PrimRange(body):
            if descendant == body or descendant.GetName() != body.GetName():
                continue
            subtree = list(Usd.PrimRange(descendant))
            if any(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in subtree):
                suffix = "_collision"
            elif any(prim.IsA(UsdGeom.Gprim) for prim in subtree):
                suffix = "_visual"
            else:
                raise RuntimeError(
                    f"body-name shadow at {descendant.GetPath()} has no geometry in its subtree"
                )
            old_path = descendant.GetPath()
            new_path = old_path.ReplaceName(f"{old_path.name}{suffix}")
            renames.append((old_path, new_path))

    # Rename deepest paths first so moving a wrapper does not invalidate a
    # separately collected child path.
    renames.sort(key=lambda pair: pair[0].pathElementCount, reverse=True)
    for old_path, new_path in renames:
        if stage.GetPrimAtPath(new_path).IsValid():
            raise RuntimeError(
                f"cannot rename {old_path} to {new_path}: destination prim already exists"
            )

    for old_path, new_path in renames:
        editor = Usd.NamespaceEditor(stage)
        if not editor.MovePrimAtPath(old_path, new_path):
            raise RuntimeError(f"failed to queue rename {old_path} -> {new_path}")
        if not editor.CanApplyEdits():
            raise RuntimeError(f"cannot rename {old_path} -> {new_path}")
        if not editor.ApplyEdits():
            raise RuntimeError(f"failed to rename {old_path} -> {new_path}")
    return len(renames)


def root_body(stage: Usd.Stage, root: Usd.Prim) -> Usd.Prim | None:
    """The rigid body no joint hangs below, or None if the base is welded.

    A joint with an empty body0 anchors its body1 to the world (the importer's
    fixed base); such a stage has no free root body.

    Raises:
        RuntimeError: if the stage is not welded yet has more or fewer than one
            free body -- a topology this script cannot place a root on, which
            must not pass for a welded base.
    """
    children = set()
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        if not joint.GetBody0Rel().GetTargets():
            return None
        children.update(joint.GetBody1Rel().GetTargets())
    bodies = [p for p in root.GetChildren() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    free = [p for p in bodies if p.GetPath() not in children]
    if len(free) != 1:
        raise RuntimeError(
            f"expected exactly one free root body under {root.GetPath()}, "
            f"found {[str(p.GetPath()) for p in free]}"
        )
    return free[0]


def place_floating_articulation_root(stage: Usd.Stage, root: Usd.Prim) -> bool:
    """Put the articulation root on the free root body of a floating-base robot.

    With the API on an ancestor Xform, PhysX picks the articulation's root
    link itself and, on this robot, chose the torso: the leg chain was then
    traversed backwards and everything that addresses "the root link" (the
    base wrench, root pose and velocity readback) acted on the torso. Welded
    bases keep the API on the robot prim, as before.

    Returns:
        True if the API was moved.
    """
    body = root_body(stage, root)
    if body is None or body.HasAPI(UsdPhysics.ArticulationRootAPI):
        return False
    for prim in list(stage.Traverse()):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    UsdPhysics.ArticulationRootAPI.Apply(body)
    print(f"  articulation root placed on the free root body {body.GetPath()}")
    return True


def flatten_bodies(usd_path: str) -> int:
    """Reparent every rigid body to the robot root, preserving world poses.

    Args:
        usd_path: Generated robot USD to rewrite in place.

    Returns:
        The number of bodies moved.

    Raises:
        RuntimeError: If the stage cannot be opened or has no rigid bodies.
    """
    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        raise RuntimeError(f"could not open {usd_path}")
    root = stage.GetDefaultPrim()
    bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if not bodies:
        raise RuntimeError(f"{usd_path} has no rigid bodies to flatten")

    already_flat = all(p.GetParent() == root for p in bodies)
    if already_flat:
        renamed = disambiguate_body_descendant_names(stage, [p.GetPath() for p in bodies])
        if renamed:
            print(f"  renamed {renamed} descendants that shadow rigid-body names")
        root_moved = place_floating_articulation_root(stage, root)
        if renamed or root_moved:
            stage.GetRootLayer().Save()
        print(f"  bodies already direct children of {root.GetPath()}; nothing to move")
        return 0

    # Capture poses before any edit, while the source hierarchy is still intact.
    transforms = {p.GetPath(): _root_relative_transform(p, root) for p in bodies}
    path_map = {p.GetPath(): root.GetPath().AppendChild(p.GetName()) for p in bodies}
    if len(set(path_map.values())) != len(path_map):
        raise RuntimeError("link names are not unique; cannot flatten by name")

    layer = stage.GetRootLayer()
    for old_path, new_path in path_map.items():
        if not Sdf.CopySpec(layer, old_path, layer, new_path):
            raise RuntimeError(f"failed to copy {old_path} -> {new_path}")

    # Each copied subtree still carries its nested descendant bodies; those now
    # exist as top-level prims in their own right, so drop the duplicates.
    for new_path in path_map.values():
        for child in stage.GetPrimAtPath(new_path).GetChildren():
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                stage.RemovePrim(child.GetPath())

    # CopySpec duplicates rather than moves, so the source chain is still there.
    # Removing the outermost original removes its whole nested subtree; leaving
    # them behind would double every rigid body in the articulation.
    for old_path in path_map:
        if old_path.GetParentPath() not in path_map:
            stage.RemovePrim(old_path)

    # The copies inherited local transforms that were relative to their former
    # parent link; restate them relative to the robot root.
    for old_path, new_path in path_map.items():
        xformable = UsdGeom.Xformable(stage.GetPrimAtPath(new_path))
        xformable.ClearXformOpOrder()
        xformable.AddTransformOp().Set(transforms[old_path])

    # Joints, filtered pairs and any other relationship still address the old
    # nested paths.
    for prim in stage.Traverse():
        for rel in prim.GetRelationships():
            targets = rel.GetTargets()
            remapped = [remap_target(t, path_map) for t in targets]
            if remapped != targets:
                rel.SetTargets(remapped)

    renamed = disambiguate_body_descendant_names(stage, list(path_map.values()))
    if renamed:
        print(f"  renamed {renamed} descendants that shadow rigid-body names")

    # The articulation root sat on the scope that held the chain; move it to the
    # robot prim so it survives the scope's removal.
    for prim in list(stage.Traverse()):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI) and prim.GetPath() not in path_map:
            if prim != root:
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                UsdPhysics.ArticulationRootAPI.Apply(root)
    place_floating_articulation_root(stage, root)

    # Remove scopes emptied by the move.
    for child in list(root.GetChildren()):
        if child.GetTypeName() == "Scope" and not child.GetChildren():
            stage.RemovePrim(child.GetPath())

    stage.GetRootLayer().Save()
    return len(path_map)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", required=True, help="robot USD to rewrite in place")
    args = parser.parse_args()
    moved = flatten_bodies(args.usd)
    print(f"Flattened {moved} rigid bodies to direct children of the robot root")


if __name__ == "__main__":
    main()
