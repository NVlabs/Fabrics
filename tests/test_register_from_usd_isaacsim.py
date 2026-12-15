#!/usr/bin/env python3
"""
Real Isaac Lab test for GeometryRegistry.register_from_usd.

Boots Isaac Lab headless, spawns a cube as a RigidObject, then registers
its collision mesh through two paths and asserts equivalence:

  (A) register_from_usd(mesh_prim, scale, usd_path)
  (B) extract_collision_mesh + register_from_trimesh (the legacy route)

The resulting warp meshes must have bit-identical points and indices, proving
the new entry point is a drop-in substitute for the manual route.

Also verifies that:
  - register_from_usd dedups on (usd_path, scale) against live USD geometry
    (same path + same scale → same geometry_id; different scale → fresh id).
  - The deduped geometry_id wires cleanly into the bridge's candidate pool
    and writes the expected mesh_id into the dynamic slot after refresh_nearest_k.
  - Scale baking works: a scaled registration produces points = verts * scale
    matching what a manual pre-scale + trimesh registration produces.

Runs in the Isaac Lab v3 environment.
"""

# -------- Isaac Lab must boot BEFORE any omni/pxr/isaaclab import --------
import argparse

from fabrics_sim.utils.isaaclab_launcher import (
    add_fabrics_isaaclab_args,
    launch_isaaclab_app,
    physics_cfg_from_args,
    publish_single_env_clone_plan,
)

_parser = argparse.ArgumentParser()
add_fabrics_isaaclab_args(_parser)
_args = _parser.parse_args()
_sim_app = launch_isaaclab_app(_args)

import sys

import numpy as np
import torch

sys.path.insert(0, 'src')
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel
from fabrics_sim.worlds.geometry_registry import GeometryRegistry
from fabrics_sim.integration.isaac_lab import IsaacLabObjectBridge
from fabrics_sim.integration.usd_utils import (
    find_collision_mesh_prim, extract_collision_mesh)


def _mesh_points(warp_mesh):
    return warp_mesh.points.numpy().astype(np.float32).reshape(-1, 3)


def _mesh_indices(warp_mesh):
    return warp_mesh.indices.numpy().astype(np.int32).reshape(-1)


def main():
    device = _args.device
    initialize_warp(device.split(':')[-1])

    import isaaclab.sim as sim_utils
    from isaaclab import cloner
    from isaaclab.assets import RigidObject, RigidObjectCfg

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=1.0 / 60.0, device=device, physics=physics_cfg_from_args(_args)))
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/defaultGroundPlane", ground_cfg)

    sim.stage.DefinePrim("/World/envs", "Xform")
    sim.stage.DefinePrim("/World/envs/env_0", "Xform")
    cube_size = 0.4
    cube_cfg = RigidObjectCfg(
        prim_path="/World/envs/env_0/Cube",
        spawn=sim_utils.MeshCuboidCfg(
            size=(cube_size, cube_size, cube_size),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3, 0.3, 1.0)),
    )
    plan = publish_single_env_clone_plan(sim, [cube_cfg])
    cube = RigidObject(cfg=cube_cfg)
    cloner.replicate(plan)
    sim.reset()
    cube.reset()

    stage = sim.stage
    cube_root = stage.GetPrimAtPath("/World/envs/env_0/Cube")
    assert cube_root.IsValid(), "Cube prim not found on stage"

    mesh_prim = find_collision_mesh_prim(cube_root)
    print(f"[usd] collision mesh prim: {mesh_prim.GetPath()}")

    # ------------------------------------------------------------------
    # (A) Register via register_from_usd — new path
    # (B) Register via extract_collision_mesh + register_from_trimesh — legacy
    # ------------------------------------------------------------------
    reg = GeometryRegistry(device=device)

    asset_path = "/assets/cube.usd"  # stable dedup key
    gid_usd = reg.register_from_usd(mesh_prim, usd_path=asset_path)
    mesh_usd = reg.get_mesh(gid_usd)

    v, f = extract_collision_mesh(mesh_prim)
    gid_tm = reg.register_from_trimesh(v, f, dedupe=False)
    mesh_tm = reg.get_mesh(gid_tm)

    np.testing.assert_array_equal(_mesh_points(mesh_usd), _mesh_points(mesh_tm))
    np.testing.assert_array_equal(_mesh_indices(mesh_usd), _mesh_indices(mesh_tm))
    print(f"[check 1] USD and trimesh paths produce identical warp mesh "
          f"({_mesh_points(mesh_usd).shape[0]} pts, "
          f"{_mesh_indices(mesh_usd).shape[0]} flat indices) — OK")

    # ------------------------------------------------------------------
    # (usd_path, scale) dedup against live USD geometry
    # ------------------------------------------------------------------
    gid_usd_dup = reg.register_from_usd(mesh_prim, usd_path=asset_path)
    assert gid_usd_dup == gid_usd, \
        f"same (path, scale) must dedup: {gid_usd_dup} vs {gid_usd}"
    assert reg.get_mesh_id(gid_usd_dup) == reg.get_mesh_id(gid_usd)

    gid_usd_scaled = reg.register_from_usd(
        mesh_prim, scale=(2.0, 2.0, 2.0), usd_path=asset_path)
    assert gid_usd_scaled != gid_usd, \
        f"different scale must get fresh id: {gid_usd_scaled} vs {gid_usd}"
    print(f"[check 2] live USD dedup: repeat → {gid_usd_dup} (=={gid_usd}); "
          f"scaled → {gid_usd_scaled} — OK")

    # Scale baking equivalence: USD(scale=s) == trimesh with v*s.
    scaled_verts = v.astype(np.float32) * np.asarray([2.0, 2.0, 2.0], dtype=np.float32)
    gid_tm_scaled = reg.register_from_trimesh(scaled_verts, f, dedupe=False)
    np.testing.assert_array_equal(
        _mesh_points(reg.get_mesh(gid_usd_scaled)),
        _mesh_points(reg.get_mesh(gid_tm_scaled)))
    print(f"[check 3] USD(scale=2x) points match trimesh with pre-scaled verts — OK")

    # ------------------------------------------------------------------
    # End-to-end: register_from_usd wires into the bridge's candidate pool
    # and refresh_nearest_k writes the expected mesh_id into the dynamic slot.
    # ------------------------------------------------------------------
    batch_size = 1
    world_dt = 1.0 / 60.0
    wm = WorldMeshesModel(
        batch_size=batch_size, max_objects_per_env=4, device=device,
        world_filename=None, world_dt=world_dt, num_dynamic_slots=1)
    env_origins = torch.zeros(batch_size, 3, dtype=torch.float32, device=device)
    bridge = IsaacLabObjectBridge(
        wm, env_origins, robot_height=0.0, device=device,
        num_candidates=1, hysteresis_radius=0.0)

    # Use the bridge's USD-aware registration helper. This replaces the
    # old manual route (registry call + direct candidate_mesh_ids write).
    gid_bridge = bridge.register_candidate_from_usd(
        0, mesh_prim, usd_path=asset_path, name="cube")
    expected_mesh_id = wm.geometry_registry.get_mesh_id(gid_bridge)
    assert bridge.candidate_mesh_ids[0, 0].item() == expected_mesh_id
    assert bridge._candidate_name_to_idx == {"cube": 0}

    # Push a pose for the candidate (world frame, xyzw quat).
    s = cube.data.root_state_w[:, :7].clone()
    bridge.push_candidate_poses(0, s)
    bridge.refresh_nearest_k()

    dyn_slot = bridge._dyn_start
    got_mesh_id = wm.mesh_ids[0, dyn_slot].item()
    assert got_mesh_id == expected_mesh_id, (
        f"dynamic slot mesh_id mismatch: got {got_mesh_id}, "
        f"expected {expected_mesh_id}")
    assert wm.mesh_indicator[0, dyn_slot].item() == 1, \
        "candidate should be collision-active by default"
    print(f"[check 4] register_candidate_from_usd → slot {dyn_slot} carries "
          f"mesh_id {got_mesh_id}, collision-active — OK")

    # Toggle by name via the set-active API (outside graph).
    bridge.set_candidate_collision_active("cube", active=False)
    bridge.refresh_nearest_k()
    assert wm.mesh_indicator[0, dyn_slot].item() == 0, \
        "mesh_indicator should be 0 after set-inactive"
    print(f"[check 5] set_candidate_collision_active('cube', active=False) → "
          f"mesh_indicator=0 after refresh — OK")

    print("\nregister_from_usd Isaac Lab integration test PASSED.")


if __name__ == "__main__":
    import os
    import traceback

    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    _sim_app.close()
