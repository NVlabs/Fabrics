"""Relationship targets survive the body flatten.

Flattening moves each rigid body to the robot root. Anything addressing a prim
*inside* a body moves with it, so following a target by exact path alone leaves
a relationship pointing at a path the move has already deleted -- a dangling
material binding or filtered pair that nothing reports.
"""

import os
import sys

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
)

from flatten_usd_bodies import (  # noqa: E402
    disambiguate_body_descendant_names,
    flatten_bodies,
    place_floating_articulation_root,
    remap_target,
)

# Parent first, matching the traversal order the script builds the map in: a
# target under link1 also carries base_link's prefix, so insertion order must
# not decide which one it follows.
_PATH_MAP = {
    Sdf.Path("/robot/Geometry/base_link"): Sdf.Path("/robot/base_link"),
    Sdf.Path("/robot/Geometry/base_link/link1"): Sdf.Path("/robot/link1"),
}


def test_body_path_is_remapped():
    assert remap_target(Sdf.Path("/robot/Geometry/base_link/link1"), _PATH_MAP) == Sdf.Path(
        "/robot/link1"
    )


def test_target_inside_a_moved_body_follows_it():
    target = Sdf.Path("/robot/Geometry/base_link/link1/shell/VisualMaterials/cover")
    assert remap_target(target, _PATH_MAP) == Sdf.Path("/robot/link1/shell/VisualMaterials/cover")


def test_unrelated_target_is_left_alone():
    target = Sdf.Path("/robot/Looks/metal")
    assert remap_target(target, _PATH_MAP) == target


def test_longest_prefix_wins_over_ancestor():
    # base_link is an ancestor of link1 and both move; a target under link1 must
    # follow link1 rather than being rewritten under base_link's new home.
    target = Sdf.Path("/robot/Geometry/base_link/link1/visuals/mesh")
    assert remap_target(target, _PATH_MAP) == Sdf.Path("/robot/link1/visuals/mesh")


def test_collision_descendants_do_not_shadow_rigid_body_name():
    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, "/robot/fingertip").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdGeom.Xform.Define(stage, "/robot/fingertip/fingertip")
    collision = UsdGeom.Mesh.Define(
        stage,
        "/robot/fingertip/fingertip/fingertip",
    ).GetPrim()
    UsdPhysics.CollisionAPI.Apply(collision)
    target = stage.GetPrimAtPath("/robot").CreateRelationship("collisionTarget")
    target.SetTargets([collision.GetPath()])

    renamed = disambiguate_body_descendant_names(
        stage,
        [Sdf.Path("/robot/fingertip")],
    )

    assert renamed == 2
    assert stage.GetPrimAtPath("/robot/fingertip/fingertip_collision").IsValid()
    collision_path = Sdf.Path("/robot/fingertip/fingertip_collision/fingertip_collision")
    assert stage.GetPrimAtPath(collision_path).IsValid()
    assert target.GetTargets() == [collision_path]
    assert not stage.GetPrimAtPath("/robot/fingertip/fingertip").IsValid()
    assert disambiguate_body_descendant_names(stage, [body.GetPath()]) == 0


def test_visual_descendants_do_not_shadow_rigid_body_name():
    # A link whose visual mesh file is named after it: the importer emits
    # <link>/<link>/<link> with no collision API anywhere in that subtree.
    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, "/robot/chassis").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdGeom.Xform.Define(stage, "/robot/chassis/chassis")
    UsdGeom.Mesh.Define(stage, "/robot/chassis/chassis/chassis")

    renamed = disambiguate_body_descendant_names(stage, [body.GetPath()])

    assert renamed == 2
    assert stage.GetPrimAtPath("/robot/chassis/chassis_visual/chassis_visual").IsValid()
    assert not stage.GetPrimAtPath("/robot/chassis/chassis").IsValid()
    assert disambiguate_body_descendant_names(stage, [body.GetPath()]) == 0


def test_body_name_shadow_requires_geometry_in_subtree():
    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, "/robot/fingertip").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdGeom.Xform.Define(stage, "/robot/fingertip/fingertip")

    with pytest.raises(
        RuntimeError,
        match="body-name shadow at /robot/fingertip/fingertip has no geometry in its subtree",
    ):
        disambiguate_body_descendant_names(stage, [body.GetPath()])


def test_already_flat_stage_still_disambiguates_collision_descendants(tmp_path):
    usd_path = tmp_path / "already_flat.usda"
    stage = Usd.Stage.CreateNew(str(usd_path))
    root = UsdGeom.Xform.Define(stage, "/robot").GetPrim()
    stage.SetDefaultPrim(root)
    body = UsdGeom.Xform.Define(stage, "/robot/fingertip").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    shadow = UsdGeom.Mesh.Define(stage, "/robot/fingertip/fingertip").GetPrim()
    UsdPhysics.CollisionAPI.Apply(shadow)
    stage.GetRootLayer().Save()

    assert flatten_bodies(str(usd_path)) == 0

    updated_stage = Usd.Stage.Open(str(usd_path))
    assert updated_stage.GetPrimAtPath("/robot/fingertip/fingertip_collision").IsValid()
    assert not updated_stage.GetPrimAtPath("/robot/fingertip/fingertip").IsValid()


def test_collision_descendant_rename_rejects_existing_destination():
    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, "/robot/fingertip").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    shadow = UsdGeom.Mesh.Define(stage, "/robot/fingertip/fingertip").GetPrim()
    UsdPhysics.CollisionAPI.Apply(shadow)
    UsdGeom.Xform.Define(stage, "/robot/fingertip/fingertip_collision")

    with pytest.raises(
        RuntimeError,
        match=(
            "cannot rename /robot/fingertip/fingertip to "
            "/robot/fingertip/fingertip_collision: destination prim already exists"
        ),
    ):
        disambiguate_body_descendant_names(
            stage,
            [Sdf.Path("/robot/fingertip")],
        )

    assert stage.GetPrimAtPath("/robot/fingertip/fingertip").IsValid()


def _two_body_robot(stage, welded):
    root = UsdGeom.Xform.Define(stage, "/robot").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    base = UsdGeom.Xform.Define(stage, "/robot/chassis").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(base)
    link = UsdGeom.Xform.Define(stage, "/robot/link1").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(link)
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/robot/Physics/j1")
    joint.GetBody0Rel().SetTargets([base.GetPath()])
    joint.GetBody1Rel().SetTargets([link.GetPath()])
    if welded:
        weld = UsdPhysics.FixedJoint.Define(stage, "/robot/Physics/root_joint")
        weld.GetBody1Rel().SetTargets([base.GetPath()])
    return root, base


def test_floating_base_gets_articulation_root_on_its_root_body():
    stage = Usd.Stage.CreateInMemory()
    root, base = _two_body_robot(stage, welded=False)

    assert place_floating_articulation_root(stage, root)

    assert base.HasAPI(UsdPhysics.ArticulationRootAPI)
    assert not root.HasAPI(UsdPhysics.ArticulationRootAPI)
    assert not place_floating_articulation_root(stage, root)


def test_ambiguous_free_bodies_raise_instead_of_passing_for_welded():
    stage = Usd.Stage.CreateInMemory()
    root, base = _two_body_robot(stage, welded=False)
    stray = UsdGeom.Xform.Define(stage, "/robot/stray").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(stray)

    with pytest.raises(RuntimeError, match="expected exactly one free root body"):
        place_floating_articulation_root(stage, root)

    assert root.HasAPI(UsdPhysics.ArticulationRootAPI)
    assert not base.HasAPI(UsdPhysics.ArticulationRootAPI)


def test_welded_base_keeps_articulation_root_on_robot_prim():
    stage = Usd.Stage.CreateInMemory()
    root, base = _two_body_robot(stage, welded=True)

    assert not place_floating_articulation_root(stage, root)

    assert root.HasAPI(UsdPhysics.ArticulationRootAPI)
    assert not base.HasAPI(UsdPhysics.ArticulationRootAPI)


@pytest.mark.parametrize("shadowing_visual", [False, True])
def test_already_flat_floating_base_gets_articulation_root_on_its_root_body(tmp_path, shadowing_visual):
    usd_path = tmp_path / "already_flat_floating.usda"
    stage = Usd.Stage.CreateNew(str(usd_path))
    _two_body_robot(stage, welded=False)
    if shadowing_visual:
        # A rename in the same pass must not short-circuit the root placement.
        UsdGeom.Mesh.Define(stage, "/robot/chassis/chassis")
    stage.GetRootLayer().Save()

    for _ in range(2):  # idempotent: the second pass finds nothing left to do
        assert flatten_bodies(str(usd_path)) == 0

        updated_stage = Usd.Stage.Open(str(usd_path))
        assert updated_stage.GetPrimAtPath("/robot/chassis").HasAPI(UsdPhysics.ArticulationRootAPI)
        assert not updated_stage.GetPrimAtPath("/robot").HasAPI(UsdPhysics.ArticulationRootAPI)
        if shadowing_visual:
            assert updated_stage.GetPrimAtPath("/robot/chassis/chassis_visual").IsValid()
        del updated_stage
