#!/usr/bin/env python3
"""
InteractiveScene multi-env smoke test for IsaacLabObjectBridge.

Fills the gap between `test_bridge_isaacsim.py` (batch=1, real Isaac Lab) and
`benchmark_bridge_scaling.py` (batch=8192, synthetic tensors). Here many
parallel envs each hold two `RigidObject` cubes spawned and cloned through
Isaac Lab's `InteractiveScene`; state flows through the bridge exactly as it
would during an RL rollout with multiple tracked objects per env.

Verifies:
  1. Scene builds; per-env cubes report distinct `root_state_w` (positions
     offset by `scene.env_origins`).
  2. After registering two candidates and pushing their poses, the bridge's
     candidate pool holds the correct per-env robot-frame poses for both.
  3. `refresh_nearest_k` writes the expected mesh_ids and poses into each
     env's two dynamic slots.
  4. Per-env teleports via `write_root_pose_to_sim` propagate distinctly
     through a subsequent push/refresh — no cross-env mixing on either cube.
  5. CUDA-graph capture of `push_all_candidate_poses + refresh_nearest_k`
     matches eager bit-for-bit at `0.00e+00` diff.
  6. Per-env reset: after `bridge.mark_env_reset([env_id])`, the next
     `update_velocities` zeros that env's dynamic-slot velocities, leaving
     other envs' finite-diff velocities untouched.
  7. Domain randomization: re-registering a candidate with a different
     geometry on a subset of envs leaves the candidate pool with distinct
     per-env `mesh_id`s in the same slot.
  8. Per-object collision masking via the name-based API: toggling
     `set_candidate_collision_active("graspable_cube", active=False)` zeros
     that slot's `mesh_indicator` on the next `refresh_nearest_k` (object
     still tracked, but fabric collision kernel skips it). Toggling back
     restores indicator=1.

Gravity is disabled on the cubes so their poses stay deterministic between
`write_root_pose_to_sim` and the next state read.

Runs in the Isaac Lab 3.0 / Isaac Sim 6.1 environment.

-----------------------------------------------------------------------------
Notes for a full dex integration:

  - Step-loop insertion point: after the env's world-state update (i.e.
    after physics/kinematics have been stepped and `RigidObject.data`
    reflects current sim state), BEFORE the fabric collision evaluation.
    Order within the step:
        1. env.scene.write_data_to_sim(); sim.step(); scene.update(dt)
        2. bridge.push_candidate_poses(i, cubes.data.root_state_w[:, :7])
           or bridge.push_all_candidate_poses((B, C, 7) tensor)
        3. bridge.refresh_nearest_k()
        4. world.update_velocities()
        5. fabric.step(...)   # reads world.mesh_ids/transforms/velocities
  - The bridge is a consumer of `RigidObject.data.root_state_w`, not a
    replacement for the env's physics writes. Keep dex's
    existing `write_root_state_to_sim` logic for initialization and
    resets; the bridge just forwards the RESULTING state into fabric.
  - Quaternion convention: Isaac Lab root pose tensors and the fabric bridge
    both use xyzw, so callers should pass `root_state_w[:, :7]` unchanged.
  - `env_origins` must be a fixed-address tensor on the same device as the
    bridge. Read once from `scene.env_origins` at construction, clone +
    move to device, pass to the bridge. Don't rebuild it each step.
  - `robot_height` is the z-offset of the robot base within its env; pass
    this explicitly per task (in most dextrah tasks it's the workbench/
    platform height so the fabric's "origin" lines up with the robot base).
  - Env resets: in dex, env_ids being reset on a given step
    are known before the bridge push call. Call
    `bridge.mark_env_reset(reset_env_ids)` OUTSIDE the captured CUDA graph
    (it uses fancy indexing) before the next `refresh_nearest_k`. The
    captured graph's `update_velocities` then consumes and auto-zeroes
    the indicator.
  - Domain randomization: if object identity/mesh varies per env across
    episodes, call `bridge.register_candidate(idx, verts, faces, env_ids=[...])`
    during the reset hook for the affected envs, then `mark_env_reset`
    on those envs so the velocity finite-diff doesn't see garbage across
    the geometry swap.
  - CUDA-graph capture: dex's own graph capture can wrap the
    `push_*` + `refresh_nearest_k` + `update_velocities` + `fabric.step`
    calls in one region. All bridge hot-path ops are graph-safe (arithmetic
    masking, scatter/gather with fixed shapes, no torch.where or fancy
    indexing). Only `mark_env_reset` and `register_candidate` need to run
    outside a captured region — both belong in the reset hook anyway.
  - Known limitation (roadmap item, not addressed here): `refresh_nearest_k`
    uses rank-based slot assignment — when the top-K composition changes,
    unrelated survivors can shift slots and have their velocity zeroed.
    For training this is "correct but noisier" — tune `hysteresis_radius`
    to reduce the frequency. Slot-stable assignment is planned.

-----------------------------------------------------------------------------
"""

# -------- Isaac Lab must boot BEFORE any pxr / omni / isaaclab import -------
import argparse

from fabrics_sim.utils.isaaclab_launcher import (
    add_fabrics_isaaclab_args,
    launch_isaaclab_app,
    physics_cfg_from_args,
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


def _batched_state_xyzw(rigid_obj):
    """Return `(N, 7)` root state in xyzw quaternion order."""
    return rigid_obj.data.root_state_w[:, :7].clone()


def main():
    device = _args.device
    initialize_warp(device.split(':')[-1])
    num_envs = 4

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import SimulationContext
    from isaaclab.utils import configclass

    # Scene cfg: TWO cubes per env (no ground plane — gravity disabled, and
    # GroundPlaneCfg is unnecessary here and can perturb deterministic poses).
    # cube_a (0.4m) and cube_b (0.2m) have distinct USD collision meshes.
    @configclass
    class CubeSceneCfg(InteractiveSceneCfg):
        cube_a = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/CubeA",
            spawn=sim_utils.MeshCuboidCfg(
                size=(0.4, 0.4, 0.4),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3, 0.3, 1.0)),
        )
        cube_b = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/CubeB",
            spawn=sim_utils.MeshCuboidCfg(
                size=(0.2, 0.2, 0.2),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.3, -0.3, 1.0)),
        )

    world_dt = 1.0 / 60.0
    sim = SimulationContext(sim_utils.SimulationCfg(device=device, dt=world_dt, physics=physics_cfg_from_args(_args)))
    scene = InteractiveScene(CubeSceneCfg(num_envs=num_envs, env_spacing=3.0))
    sim.reset()

    cubes_a: RigidObject = scene["cube_a"]
    cubes_b: RigidObject = scene["cube_b"]
    env_origins = scene.env_origins.clone().to(device)  # (N, 3)
    print(f"[scene] {num_envs} envs built; env_origins:\n{env_origins}")

    # ------------------------------------------------------------------
    # Check 1: per-env cubes have distinct world poses (origin-offset applied).
    # ------------------------------------------------------------------
    init_a_local = torch.tensor([0.3, 0.3, 1.0], device=device)
    init_b_local = torch.tensor([-0.3, -0.3, 1.0], device=device)
    expected_world_a = env_origins + init_a_local
    expected_world_b = env_origins + init_b_local
    np.testing.assert_allclose(
        cubes_a.data.root_state_w[:, :3].detach().cpu().numpy(),
        expected_world_a.detach().cpu().numpy(),
        atol=1e-4, err_msg="cube_a per-env world positions off")
    np.testing.assert_allclose(
        cubes_b.data.root_state_w[:, :3].detach().cpu().numpy(),
        expected_world_b.detach().cpu().numpy(),
        atol=1e-4, err_msg="cube_b per-env world positions off")
    print(f"[check 1] both cubes' per-env world positions = env_origins + init_local — OK")

    # ------------------------------------------------------------------
    # Pull shared collision meshes from env_0's prims.
    # ------------------------------------------------------------------
    cube_a_prim = scene.stage.GetPrimAtPath("/World/envs/env_0/CubeA")
    cube_b_prim = scene.stage.GetPrimAtPath("/World/envs/env_0/CubeB")
    mesh_prim_a = find_collision_mesh_prim(cube_a_prim)
    mesh_prim_b = find_collision_mesh_prim(cube_b_prim)
    verts_a, faces_a = extract_collision_mesh(mesh_prim_a)
    verts_b, faces_b = extract_collision_mesh(mesh_prim_b)
    print(f"[usd] cube_a: {verts_a.shape[0]} verts, cube_b: {verts_b.shape[0]} verts")

    # ------------------------------------------------------------------
    # Bridge: 2 candidates (one per cube type), 2 dynamic slots.
    # ------------------------------------------------------------------
    wm = WorldMeshesModel(
        batch_size=num_envs, max_objects_per_env=5, device=device,
        world_filename=None, world_dt=world_dt, num_dynamic_slots=2)
    bridge = IsaacLabObjectBridge(
        wm, env_origins, robot_height=0.0, device=device,
        num_candidates=2, hysteresis_radius=0.0)
    gid_a = bridge.register_candidate(0, verts_a, faces_a, name="cube_a")
    gid_b = bridge.register_candidate(1, verts_b, faces_b, name="graspable_cube")
    mesh_id_a = wm.geometry_registry.get_mesh_id(gid_a)
    mesh_id_b = wm.geometry_registry.get_mesh_id(gid_b)
    print(f"[bridge] candidate 0 -> mesh_id_a={mesh_id_a}, "
          f"candidate 1 -> mesh_id_b={mesh_id_b}")

    # Push both candidates in one batched call: (N, 2, 7).
    def batched_both_xyzw():
        return torch.stack(
            [_batched_state_xyzw(cubes_a), _batched_state_xyzw(cubes_b)],
            dim=1)  # (N, 2, 7)

    bridge.push_all_candidate_poses(batched_both_xyzw())
    bridge.refresh_nearest_k()

    # ------------------------------------------------------------------
    # Check 2: candidate pool holds per-env robot-frame poses for both cubes.
    # ------------------------------------------------------------------
    cand_pose_np = bridge.candidate_transforms.detach().cpu().numpy()  # (N, 2, 7)
    expected_robot_a = (expected_world_a - env_origins).detach().cpu().numpy()
    expected_robot_b = (expected_world_b - env_origins).detach().cpu().numpy()
    np.testing.assert_allclose(cand_pose_np[:, 0, :3], expected_robot_a, atol=1e-5,
                               err_msg="candidate 0 robot-frame pos wrong")
    np.testing.assert_allclose(cand_pose_np[:, 1, :3], expected_robot_b, atol=1e-5,
                               err_msg="candidate 1 robot-frame pos wrong")
    print(f"[check 2] both candidates' robot-frame positions correct per env — OK")

    # ------------------------------------------------------------------
    # Check 3: refresh_nearest_k writes correct mesh_ids and poses in both
    # dynamic slots. refresh_nearest_k sorts top_idx ascending, so slot 0 (dyn)
    # gets candidate 0 (mesh_id_a) and slot 1 (dyn) gets candidate 1 (mesh_id_b).
    # ------------------------------------------------------------------
    dyn0 = bridge._dyn_start       # first dynamic slot
    dyn1 = bridge._dyn_start + 1   # second dynamic slot
    slot0_ids = wm.mesh_ids[:, dyn0].detach().cpu().numpy()
    slot1_ids = wm.mesh_ids[:, dyn1].detach().cpu().numpy()
    assert (slot0_ids == mesh_id_a).all(), f"slot 0 mesh_ids != mesh_id_a: {slot0_ids}"
    assert (slot1_ids == mesh_id_b).all(), f"slot 1 mesh_ids != mesh_id_b: {slot1_ids}"
    slot0_pose = wm.mesh_transforms[:, dyn0, :].detach().cpu().numpy()
    slot1_pose = wm.mesh_transforms[:, dyn1, :].detach().cpu().numpy()
    np.testing.assert_allclose(slot0_pose[:, :3], expected_robot_a, atol=1e-5)
    np.testing.assert_allclose(slot1_pose[:, :3], expected_robot_b, atol=1e-5)
    print(f"[check 3] dyn slots carry (mesh_id_a, mesh_id_b) and correct per-env poses — OK")

    # ------------------------------------------------------------------
    # Check 4: per-env teleport of both cubes propagates distinctly.
    # ------------------------------------------------------------------
    # Keep cube_a in +x/+y half-space and cube_b in -x/-y half-space so the
    # 0.4m and 0.2m cubes never overlap — otherwise PhysX collision-resolves
    # them during sim.step() and the read-back pose drifts from the teleport.
    targets_a_local = torch.tensor([
        [0.35,  0.35, 0.5], [0.50,  0.30, 0.6], [0.30, 0.45, 0.7], [0.40,  0.50, 0.8],
    ], device=device)
    targets_b_local = torch.tensor([
        [-0.35, -0.35, 0.4], [-0.50, -0.30, 0.55], [-0.30, -0.45, 0.65], [-0.40, -0.50, 0.75],
    ], device=device)
    identity_xyzw = torch.zeros(num_envs, 4, device=device)
    identity_xyzw[:, 3] = 1.0
    cubes_a.write_root_pose_to_sim(
        torch.cat([env_origins + targets_a_local, identity_xyzw], dim=-1))
    cubes_b.write_root_pose_to_sim(
        torch.cat([env_origins + targets_b_local, identity_xyzw], dim=-1))
    scene.write_data_to_sim(); sim.step(); scene.update(world_dt)

    bridge.push_all_candidate_poses(batched_both_xyzw())
    bridge.refresh_nearest_k()
    slot0_pose2 = wm.mesh_transforms[:, dyn0, :].detach().cpu().numpy()
    slot1_pose2 = wm.mesh_transforms[:, dyn1, :].detach().cpu().numpy()
    np.testing.assert_allclose(slot0_pose2[:, :3], targets_a_local.cpu().numpy(), atol=1e-4)
    np.testing.assert_allclose(slot1_pose2[:, :3], targets_b_local.cpu().numpy(), atol=1e-4)
    print(f"[check 4] per-env teleports of both cubes tracked distinctly — OK")

    # ------------------------------------------------------------------
    # Check 5: CUDA-graph capture of push_all + refresh matches eager.
    # ------------------------------------------------------------------
    batched_in = batched_both_xyzw()  # (N, 2, 7) — mutated and replayed

    bridge.push_all_candidate_poses(batched_in)
    bridge.refresh_nearest_k()

    torch_stream = torch.cuda.Stream(device=device)
    warp_stream = wp.stream_from_torch(torch_stream)
    with torch.cuda.stream(torch_stream), wp.ScopedStream(warp_stream):
        for _ in range(3):
            bridge.push_all_candidate_poses(batched_in)
            bridge.refresh_nearest_k()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with wp.ScopedStream(warp_stream), torch.cuda.graph(graph, stream=torch_stream):
        bridge.push_all_candidate_poses(batched_in)
        bridge.refresh_nearest_k()

    # Mutate to a shifted state for replay.
    shifted_world_a = env_origins + (targets_a_local + 0.05)
    shifted_world_b = env_origins + (targets_b_local + 0.05)
    batched_in[:, 0, :3].copy_(shifted_world_a)
    batched_in[:, 1, :3].copy_(shifted_world_b)
    batched_in[:, :, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device)

    with torch.cuda.stream(torch_stream):
        graph.replay()
    torch.cuda.synchronize()
    graph_slot0 = wm.mesh_transforms[:, dyn0, :].clone()
    graph_slot1 = wm.mesh_transforms[:, dyn1, :].clone()
    graph_ids0 = wm.mesh_ids[:, dyn0].clone()
    graph_ids1 = wm.mesh_ids[:, dyn1].clone()

    bridge.push_all_candidate_poses(batched_in)
    bridge.refresh_nearest_k()
    eager_slot0 = wm.mesh_transforms[:, dyn0, :].clone()
    eager_slot1 = wm.mesh_transforms[:, dyn1, :].clone()
    eager_ids0 = wm.mesh_ids[:, dyn0].clone()
    eager_ids1 = wm.mesh_ids[:, dyn1].clone()

    diff = max((graph_slot0 - eager_slot0).abs().max().item(),
               (graph_slot1 - eager_slot1).abs().max().item())
    assert (graph_ids0 == eager_ids0).all() and (graph_ids1 == eager_ids1).all()
    assert diff == 0.0, f"graph vs eager pose diff = {diff:.3e}, expected 0"
    print(f"[check 5] CUDA-graph replay matches eager on both slots: diff {diff:.2e} — OK")

    # ------------------------------------------------------------------
    # Check 6: per-env reset zeros velocity for marked env, leaves others.
    # Sequence of three steps — initialize, move-everyone, mark-env0 + move:
    #   step A: establish prev == curr, velocities = 0.
    #   step B: move all cubes by +delta, velocities should be ~delta/dt.
    #   step C: mark_env_reset([0]) + move all by +delta — env 0 vel = 0,
    #           other envs still ~delta/dt.
    # ------------------------------------------------------------------
    # Reset both cubes to known positions so we can reason about pose deltas.
    init_a_world = env_origins + init_a_local
    init_b_world = env_origins + init_b_local
    cubes_a.write_root_pose_to_sim(torch.cat([init_a_world, identity_xyzw], dim=-1))
    cubes_b.write_root_pose_to_sim(torch.cat([init_b_world, identity_xyzw], dim=-1))
    scene.write_data_to_sim(); sim.step(); scene.update(world_dt)

    # Step A — initialize velocity tracking (prev <- curr, vels zeroed).
    bridge.push_all_candidate_poses(batched_both_xyzw())
    bridge.refresh_nearest_k()
    wm.update_velocities()

    # Step B — move all cubes by delta_x along +x (world), then push+refresh+update.
    delta_x = 0.1
    cubes_a.write_root_pose_to_sim(torch.cat(
        [init_a_world + torch.tensor([delta_x, 0, 0], device=device), identity_xyzw], dim=-1))
    cubes_b.write_root_pose_to_sim(torch.cat(
        [init_b_world + torch.tensor([delta_x, 0, 0], device=device), identity_xyzw], dim=-1))
    scene.write_data_to_sim(); sim.step(); scene.update(world_dt)
    bridge.push_all_candidate_poses(batched_both_xyzw())
    bridge.refresh_nearest_k()
    wm.update_velocities()

    expected_vx = delta_x / world_dt
    vels_b_slot0 = wm.mesh_velocities[:, dyn0, :3].detach().cpu().numpy()  # (N, 3)
    vels_b_slot1 = wm.mesh_velocities[:, dyn1, :3].detach().cpu().numpy()
    np.testing.assert_allclose(vels_b_slot0[:, 0], expected_vx, atol=1e-3,
        err_msg="step B: all envs should have vx ~ delta_x/dt on slot 0")
    np.testing.assert_allclose(vels_b_slot1[:, 0], expected_vx, atol=1e-3,
        err_msg="step B: all envs should have vx ~ delta_x/dt on slot 1")

    # Step C — mark env 0 reset, move all cubes by another delta.
    bridge.mark_env_reset([0])
    cubes_a.write_root_pose_to_sim(torch.cat(
        [init_a_world + torch.tensor([2 * delta_x, 0, 0], device=device), identity_xyzw], dim=-1))
    cubes_b.write_root_pose_to_sim(torch.cat(
        [init_b_world + torch.tensor([2 * delta_x, 0, 0], device=device), identity_xyzw], dim=-1))
    scene.write_data_to_sim(); sim.step(); scene.update(world_dt)
    bridge.push_all_candidate_poses(batched_both_xyzw())
    bridge.refresh_nearest_k()
    wm.update_velocities()

    vels_c_slot0 = wm.mesh_velocities[:, dyn0, :3].detach().cpu().numpy()
    vels_c_slot1 = wm.mesh_velocities[:, dyn1, :3].detach().cpu().numpy()
    # env 0: zeroed by mark_env_reset on BOTH slots
    np.testing.assert_allclose(vels_c_slot0[0], 0.0, atol=1e-6,
        err_msg="env 0 slot 0 velocity should be zero after mark_env_reset")
    np.testing.assert_allclose(vels_c_slot1[0], 0.0, atol=1e-6,
        err_msg="env 0 slot 1 velocity should be zero after mark_env_reset")
    # envs 1..N-1: still ~delta_x/dt on both slots
    np.testing.assert_allclose(vels_c_slot0[1:, 0], expected_vx, atol=1e-3,
        err_msg="non-reset envs should retain vx on slot 0")
    np.testing.assert_allclose(vels_c_slot1[1:, 0], expected_vx, atol=1e-3,
        err_msg="non-reset envs should retain vx on slot 1")
    print(f"[check 6] mark_env_reset([0]) zeroed env 0 vels; "
          f"envs 1..3 retained vx~{expected_vx:.2f} — OK")

    # ------------------------------------------------------------------
    # Check 7: domain randomization — re-register candidate 1 with cube_a's
    # geometry on envs [2, 3] while envs [0, 1] keep cube_b's. After a
    # push+refresh, slot 1 mesh_ids should differ by env.
    # (In a real reset hook: call mark_env_reset([2, 3]) too, so the
    # velocity finite-diff across the geometry swap produces zero. We do
    # that here as well.)
    # ------------------------------------------------------------------
    bridge.register_candidate(1, verts_a, faces_a, env_ids=[2, 3])
    bridge.mark_env_reset([2, 3])
    # Push again so the pool transforms reflect current state and the new
    # mesh_id assignment shows up in slot 1 after refresh.
    bridge.push_all_candidate_poses(batched_both_xyzw())
    bridge.refresh_nearest_k()

    slot1_ids_rand = wm.mesh_ids[:, dyn1].detach().cpu().numpy()
    # envs 0, 1 → mesh_id_b (cube_b still); envs 2, 3 → mesh_id_a (cube_a)
    assert slot1_ids_rand[0] == mesh_id_b and slot1_ids_rand[1] == mesh_id_b, \
        f"envs 0,1 should keep mesh_id_b; got {slot1_ids_rand}"
    assert slot1_ids_rand[2] == mesh_id_a and slot1_ids_rand[3] == mesh_id_a, \
        f"envs 2,3 should have mesh_id_a in slot 1; got {slot1_ids_rand}"
    print(f"[check 7] domain randomization: slot 1 mesh_ids = {slot1_ids_rand.tolist()} "
          f"(envs 0,1→cube_b, envs 2,3→cube_a) — OK")

    # ------------------------------------------------------------------
    # Check 8: per-object collision masking via the name-based API.
    # The graspable candidate should stop triggering collision responses when
    # the policy takes control of it, but its pose/velocity tracking should
    # continue unchanged. We verify by asserting mesh_indicator flips to 0
    # for the affected slots after the next refresh, while mesh_id and
    # transform writes are untouched.
    # ------------------------------------------------------------------
    # Reset domain rando from check 7 so slot 1 is cube_b on every env again
    # (keeps check 8 reasoning simple).
    bridge.register_candidate(1, verts_b, faces_b, env_ids=[2, 3])
    bridge.mark_env_reset([2, 3])
    bridge.push_all_candidate_poses(batched_both_xyzw())
    bridge.refresh_nearest_k()
    # Baseline: both slots active on all envs.
    assert (wm.mesh_indicator[:, dyn0] == 1).all()
    assert (wm.mesh_indicator[:, dyn1] == 1).all()

    # Toggle graspable_cube OFF for envs [0, 2]; on for envs [1, 3].
    bridge.set_candidate_collision_active(
        "graspable_cube", env_ids=[0, 2], active=False)
    mesh_id_b_now = wm.geometry_registry.get_mesh_id(gid_b)
    bridge.push_all_candidate_poses(batched_both_xyzw())
    bridge.refresh_nearest_k()
    ind_slot1 = wm.mesh_indicator[:, dyn1].detach().cpu().numpy()
    assert ind_slot1[0] == 0 and ind_slot1[2] == 0, \
        f"envs 0 and 2 should have slot 1 indicator=0; got {ind_slot1}"
    assert ind_slot1[1] == 1 and ind_slot1[3] == 1, \
        f"envs 1 and 3 should still be active; got {ind_slot1}"
    # mesh_id + transform still written (bridge still tracks the object)
    assert (wm.mesh_ids[:, dyn1] == mesh_id_b_now).all(), \
        "mesh_id should be unchanged when toggling collision-active off"
    # slot 0 (cube_a) unaffected
    assert (wm.mesh_indicator[:, dyn0] == 1).all(), \
        "untoggled slot 0 must remain collision-active"
    print(f"[check 8a] toggling 'graspable_cube' off in envs [0,2]: "
          f"slot 1 indicators = {ind_slot1.tolist()} "
          f"(mesh_ids and slot 0 untouched) — OK")

    # Toggle back on for all envs → indicator returns to 1.
    bridge.set_candidate_collision_active("graspable_cube", active=True)
    bridge.refresh_nearest_k()
    ind_slot1_back = wm.mesh_indicator[:, dyn1].detach().cpu().numpy()
    assert (ind_slot1_back == 1).all(), \
        f"re-enabled: all slot 1 indicators should be 1; got {ind_slot1_back}"
    print(f"[check 8b] toggling back on → slot 1 indicators = {ind_slot1_back.tolist()} — OK")

    print("\nInteractiveScene multi-env bridge test PASSED (8 checks).")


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
