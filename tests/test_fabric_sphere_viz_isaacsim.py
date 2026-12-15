#!/usr/bin/env python3
# ruff: noqa: E402  # App bootstrapping precedes simulation imports.
"""Isaac Lab smoke test for FabricSphereViz on the live stage.

Run in an Isaac Lab environment:
    OMNI_KIT_ACCEPT_EULA=YES python tests/test_fabric_sphere_viz_isaacsim.py --viz kit
"""

import argparse
import os
import sys
import traceback

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
sys.stdout.reconfigure(line_buffering=True)

import numpy as np

SPECS = (
    ("link_a_sphere1", "link_a", (0.10, 0.20, 0.30), 0.050),
    ("link_a_sphere2", "link_a", (0.20, 0.10, 0.35), 0.040),
)


def _make_live_stage(stage):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, Vt

    from fabrics_sim.visualization import fabric_sphere_viz as viz_utils

    UsdGeom.Xform.Define(stage, "/World/Robot")

    color = Vt.Vec3fArray([Gf.Vec3f(0.1, 0.85, 0.25)])
    for name, parent, xyz, radius in SPECS:
        link = UsdGeom.Xform.Define(stage, f"/World/Robot/{parent}")
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        scope_path = f"/World/Robot/{parent}/{viz_utils.SPHERE_SCOPE}"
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

    return stage


def main():
    from fabrics_sim.utils.isaaclab_launcher import (
        add_fabrics_isaaclab_args,
        launch_isaaclab_app,
        physics_cfg_from_args,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    add_fabrics_isaaclab_args(parser)
    parser.set_defaults(visualizer=["kit"])
    args = parser.parse_args()
    if "kit" not in args.visualizer:
        parser.error("This stage-geometry check requires --viz kit")
    simulation_app = launch_isaaclab_app(args)
    import isaaclab.sim as sim_utils

    sim_cfg = sim_utils.SimulationCfg(
        dt=1.0 / 120.0, device=args.device, physics=physics_cfg_from_args(args)
    )
    sim_cfg.render_interval = 1
    sim_cfg.gravity = (0.0, 0.0, -9.81)
    context_manager = sim_utils.build_simulation_context(
        create_new_stage=True,
        sim_cfg=sim_cfg,
        add_ground_plane=False,
        add_lighting=False,
    )
    sim = context_manager.__enter__()
    try:
        from pxr import UsdGeom

        from fabrics_sim.visualization.fabric_sphere_viz import FabricSphereViz

        stage = _make_live_stage(sim.stage)
        frames = [spec[0] for spec in SPECS]
        viz = FabricSphereViz(
            stage,
            ["/World/Robot"],
            frames,
            world_overlay=True,
            overlay_root="/World/FabricCollisionSphereViz",
        )
        assert viz.num_found == len(SPECS), f"bound {viz.num_found} spheres"

        viz.set_visible(True)
        target = np.array([[0.5, -0.25, 0.75], [0.6, -0.2, 0.8]], dtype=np.float32)
        viz.set_world_positions(target)
        assert viz.max_world_position_error(target) == 0.0

        signed_distance = np.full((1, len(SPECS)), 1.0)
        signed_distance[0, 0] = -0.05
        viz.update(signed_distance, engage_depth=0.1)

        prim0 = stage.GetPrimAtPath("/World/Robot/link_a/FabricCollisionSpheres/link_a_sphere1")
        visibility = UsdGeom.Imageable(prim0).ComputeVisibility()
        assert visibility == UsdGeom.Tokens.invisible

        marker_prim = stage.GetPrimAtPath("/World/FabricCollisionSphereViz")
        assert marker_prim.GetTypeName() == "PointInstancer"
        assert not any(
            prim.GetPath().pathString.startswith("/World/FabricCollisionSphereViz/env_")
            for prim in stage.Traverse()
        )
        print("fabric_sphere_viz Isaac Lab smoke test PASSED.", flush=True)
    except BaseException:
        # Kit shutdown can exit the process before an outer handler runs.
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    finally:
        try:
            context_manager.__exit__(None, None, None)
        finally:
            simulation_app.close()


if __name__ == "__main__":
    main()
