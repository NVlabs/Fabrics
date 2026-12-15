"""Tests for FabricSphereViz on a small in-memory USD stage.

The visualizer only needs baked sphere prims under each link's
``FabricCollisionSpheres`` scope. URDF-to-USD conversion and USD-to-URDF sync
tooling are covered in the model/tooling branch, so this test creates the
minimal authored USD layout directly.
"""

import numpy as np
import pytest

SPECS = (
    ("link_a_sphere1", "link_a", (0.10, 0.20, 0.30), 0.050),
    ("link_a_sphere2", "link_a", (0.20, 0.10, 0.35), 0.040),
    ("link_b_sphere1", "link_b", (-0.10, 0.05, 0.20), 0.025),
)
N_SPHERES = len(SPECS)


def _populate_robot(stage, link_names):
    """Build a minimal robot with one Xform per link."""
    from pxr import UsdGeom, UsdPhysics

    UsdGeom.Xform.Define(stage, "/Robot")
    for link_name in link_names:
        link = UsdGeom.Xform.Define(stage, f"/Robot/{link_name}")
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    return stage


def _make_robot_stage(specs=SPECS):
    from pxr import Usd

    stage = _populate_robot(Usd.Stage.CreateInMemory(), sorted({spec[1] for spec in specs}))
    _bake_test_spheres(stage, specs)
    return stage


def _bake_test_spheres(stage, specs):
    from pxr import Gf, Sdf, UsdGeom, Vt

    from fabrics_sim.visualization import fabric_sphere_viz as viz_utils

    color = Vt.Vec3fArray([Gf.Vec3f(0.1, 0.85, 0.25)])
    for name, parent, xyz, radius in specs:
        scope_path = f"/Robot/{parent}/{viz_utils.SPHERE_SCOPE}"
        if not stage.GetPrimAtPath(scope_path):
            UsdGeom.Scope.Define(stage, scope_path)

        sphere_xform = UsdGeom.Xform.Define(stage, f"{scope_path}/{name}")
        sphere_xform.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        sphere_xform.AddScaleOp().Set(Gf.Vec3f(radius, radius, radius))
        prim = sphere_xform.GetPrim()

        geom = UsdGeom.Sphere.Define(
            stage, prim.GetPath().AppendChild(viz_utils.SPHERE_GEOMETRY_NAME)
        )
        geom.GetRadiusAttr().Set(1.0)
        UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
            "displayColor", Sdf.ValueTypeNames.Color3fArray
        ).Set(color)
        sphere_xform.MakeInvisible()


def _sphere_path(idx):
    name, parent = SPECS[idx][0], SPECS[idx][1]
    return f"/Robot/{parent}/FabricCollisionSpheres/{name}"


def test_baked_sphere_detection():
    pytest.importorskip("pxr")
    from pxr import UsdGeom

    from fabrics_sim.visualization import fabric_sphere_viz as viz_utils

    stage = _make_robot_stage()
    spheres = [p for p in stage.Traverse() if viz_utils._is_baked_sphere_frame(p)]
    assert len(spheres) == N_SPHERES

    for prim in spheres:
        assert prim.GetParent().GetName() == viz_utils.SPHERE_SCOPE
        assert prim.GetTypeName() == "Xform"
        assert viz_utils._sphere_geometry(prim).GetTypeName() == "Sphere"
        assert "PhysicsCollisionAPI" not in prim.GetAppliedSchemas()
        assert UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible
        assert UsdGeom.Sphere(viz_utils._sphere_geometry(prim)).GetRadiusAttr().Get() > 0.0


def test_sphere_viz_toggle_and_color():
    pytest.importorskip("pxr")
    from pxr import UsdGeom

    from fabrics_sim.visualization.fabric_sphere_viz import FabricSphereViz

    stage = _make_robot_stage()
    frames = [spec[0] for spec in SPECS]
    viz = FabricSphereViz(stage, ["/Robot"], frames, use_prim_view=False)
    assert viz.num_found == N_SPHERES

    prim0 = stage.GetPrimAtPath(_sphere_path(0))
    viz.set_visible(True)
    assert UsdGeom.Imageable(prim0).ComputeVisibility() == UsdGeom.Tokens.inherited
    viz.set_visible(False)
    assert UsdGeom.Imageable(prim0).ComputeVisibility() == UsdGeom.Tokens.invisible

    signed_distance = np.full((1, N_SPHERES), 1.0)
    signed_distance[0, 0] = -0.05
    viz.update(signed_distance, engage_depth=0.1)
    color0 = UsdGeom.PrimvarsAPI(prim0).GetPrimvar("displayColor").Get()[0]
    color1 = (
        UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(_sphere_path(1)))
        .GetPrimvar("displayColor")
        .Get()[0]
    )
    assert color0[0] == pytest.approx(1.0)
    assert color0[1] == pytest.approx(0.0)
    assert color1[0] == pytest.approx(0.0)
    assert color1[1] == pytest.approx(1.0)


def test_sphere_viz_set_world_positions_on_baked_prims():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    from fabrics_sim.visualization.fabric_sphere_viz import FabricSphereViz

    stage = _make_robot_stage(SPECS[:2])
    frames = [spec[0] for spec in SPECS[:2]]
    viz = FabricSphereViz(stage, ["/Robot"], frames, use_prim_view=False)
    target = np.array([[0.5, -0.25, 0.75], [0.6, -0.2, 0.8]], dtype=np.float32)

    viz.set_world_positions(target)
    assert viz.max_world_position_error(target) == pytest.approx(0.0, abs=1e-7)

    for idx, expected in enumerate(target):
        prim = stage.GetPrimAtPath(_sphere_path(idx))
        world = (
            UsdGeom.Xformable(prim)
            .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            .ExtractTranslation()
        )
        assert tuple(world) == pytest.approx(tuple(expected.tolist()))


def test_sphere_viz_handles_missing_robot_path():
    pytest.importorskip("pxr")
    from fabrics_sim.visualization.fabric_sphere_viz import FabricSphereViz

    stage = _make_robot_stage()
    frames = [spec[0] for spec in SPECS]
    viz = FabricSphereViz(stage, ["/DoesNotExist"], frames, use_prim_view=False)
    assert viz.num_found == 0
    viz.set_visible(True)
    viz.update(np.zeros((1, N_SPHERES)))
