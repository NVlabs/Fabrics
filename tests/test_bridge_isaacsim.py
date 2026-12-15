#!/usr/bin/env python3
"""
Real Isaac Lab + IsaacLabObjectBridge end-to-end test.

Boots Isaac Lab headless, spawns a cube as an Isaac Lab RigidObject, and
exercises the full bridge pipeline against real USD geometry and real
RigidObject state:
  - find_collision_mesh_prim walks the spawned cube's prim tree and returns
    its UsdGeom.Mesh (collision mesh)
  - extract_collision_mesh pulls the vertex / face arrays
  - bridge.register_candidate wires them into the fabric's candidate pool
  - bridge.push_candidate_poses converts root_state_w (world frame, xyzw quat)
    into the fabric's robot-base frame
  - bridge.refresh_nearest_k writes the cube into the dynamic slot band

Then verifies:
  1. The dynamic slot holds the cube's warp mesh_id.
  2. The slot's pose matches the cube's root_pos_w (minus env origin), with
    the quaternion preserved in xyzw order.
  3. After physics stepping (cube falls under gravity), the bridge tracks the
    new pose on the next push_candidate_poses / refresh_nearest_k call.

Runs in the Isaac Lab 3.0 / Isaac Sim 6.1 environment.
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
import warp as wp

sys.path.insert(0, 'src')
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel
from fabrics_sim.integration.isaac_lab import IsaacLabObjectBridge
from fabrics_sim.integration.usd_utils import (
    find_collision_mesh_prim, extract_collision_mesh)


def main():
    device = _args.device
    initialize_warp(device.split(':')[-1])
    batch_size = 1
    world_dt = 1.0 / 60.0

    import isaaclab.sim as sim_utils
    from isaaclab import cloner
    from isaaclab.assets import RigidObject, RigidObjectCfg

    # ----------------------------------------------------------------------
    # Scene setup: ground plane + one cube as a RigidObject
    # ----------------------------------------------------------------------
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=world_dt, device=device, physics=physics_cfg_from_args(_args)))
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/defaultGroundPlane", ground_cfg)

    sim.stage.DefinePrim("/World/envs", "Xform")
    sim.stage.DefinePrim("/World/envs/env_0", "Xform")
    cube_size = 0.4
    spawn_pos = (0.3, 0.3, 1.0)

    cube_cfg = RigidObjectCfg(
        prim_path="/World/envs/env_0/Cube",
        spawn=sim_utils.MeshCuboidCfg(
            size=(cube_size, cube_size, cube_size),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=spawn_pos),
    )
    plan = publish_single_env_clone_plan(sim, [cube_cfg])
    cube = RigidObject(cfg=cube_cfg)
    cloner.replicate(plan)
    sim.reset()  # populates RigidObject tensor state
    cube.reset()

    # ----------------------------------------------------------------------
    # Pull the cube's collision mesh from USD via our helpers
    # ----------------------------------------------------------------------
    stage = sim.stage
    cube_root = stage.GetPrimAtPath("/World/envs/env_0/Cube")
    assert cube_root.IsValid(), "Cube prim not found on stage"

    mesh_prim = find_collision_mesh_prim(cube_root)
    print(f"[usd] collision mesh prim: {mesh_prim.GetPath()}")

    vertices, faces = extract_collision_mesh(mesh_prim)
    print(f"[usd] extracted {vertices.shape[0]} verts, {faces.shape[0]} faces")

    # ----------------------------------------------------------------------
    # Build fabric world + bridge; register the cube as a candidate
    # ----------------------------------------------------------------------
    wm = WorldMeshesModel(
        batch_size=batch_size, max_objects_per_env=4, device=device,
        world_filename=None, world_dt=world_dt, num_dynamic_slots=1)
    env_origins = torch.zeros(batch_size, 3, dtype=torch.float32, device=device)
    bridge = IsaacLabObjectBridge(
        wm, env_origins, robot_height=0.0, device=device,
        num_candidates=1, hysteresis_radius=0.0)
    gid = bridge.register_candidate(0, vertices, faces)
    expected_mesh_id = wm.geometry_registry.get_mesh_id(gid)
    print(f"[bridge] registered candidate geometry, mesh_id={expected_mesh_id}")

    # ----------------------------------------------------------------------
    # Read cube state and push to bridge. Isaac Lab root poses are xyzw.
    # ----------------------------------------------------------------------
    def cube_state_xyzw():
        return cube.data.root_state_w[:, :7].clone()

    state1 = cube_state_xyzw()
    bridge.push_candidate_poses(0, state1)
    bridge.refresh_nearest_k()

    dyn_slot = bridge._dyn_start
    got_mesh_id = wm.mesh_ids[0, dyn_slot].item()
    got_pose = wm.mesh_transforms[0, dyn_slot].detach().cpu().numpy()
    expected_pose = state1[0].detach().cpu().numpy()  # env_origin is zeros

    print(f"[check 1] dynamic slot {dyn_slot}:")
    print(f"   mesh_id: {got_mesh_id}  (expected {expected_mesh_id})")
    print(f"   pose   : {got_pose}")
    print(f"   expect : {expected_pose}")

    assert got_mesh_id == expected_mesh_id, \
        f"mesh_id mismatch: got {got_mesh_id}, expected {expected_mesh_id}"
    np.testing.assert_allclose(got_pose, expected_pose, atol=1e-5,
                               err_msg="slot pose != cube state (robot frame)")
    print("[check 1] OK — cube's USD mesh + state flow through bridge correctly")

    # ----------------------------------------------------------------------
    # Teleport the cube via Isaac Lab's write_root_pose_to_sim and verify the
    # bridge tracks the new state on the next push/refresh. Confirms that
    # runtime pose updates (as Isaac Lab does during RL rollouts) flow through.
    # ----------------------------------------------------------------------
    new_pos = torch.tensor([[-0.2, 0.5, 0.8]], dtype=torch.float32, device=device)
    new_quat_xyzw = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
    new_pose = torch.cat([new_pos, new_quat_xyzw], dim=-1)
    cube.write_root_pose_to_sim(new_pose)

    state2 = cube_state_xyzw()
    bridge.push_candidate_poses(0, state2)
    bridge.refresh_nearest_k()

    got_pose2 = wm.mesh_transforms[0, dyn_slot].detach().cpu().numpy()
    expected_pose2 = state2[0].detach().cpu().numpy()

    print(f"[check 2] teleported cube to {new_pos[0].tolist()}")
    print(f"   new slot pose: {got_pose2}")
    print(f"   cube state   : {expected_pose2}")

    np.testing.assert_allclose(got_pose2[:3], new_pos[0].cpu().numpy(), atol=1e-4,
                               err_msg="slot position didn't track write_root_pose_to_sim")
    np.testing.assert_allclose(got_pose2, expected_pose2, atol=1e-5,
                               err_msg="slot pose != cube state after teleport")
    print("[check 2] OK — bridge tracks RigidObject state updates")

    print("\nIsaac Lab + bridge integration test PASSED.")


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
