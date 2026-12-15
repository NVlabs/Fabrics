#!/usr/bin/env python3
"""
Test IsaacLabObjectBridge MVP without requiring a Kit runtime.

Verifies:
  1. register_override wires a trimesh-sourced geometry into a YAML slot and
     swaps mesh_ids accordingly.
  2. push_poses converts world-frame poses to robot-base frame correctly.
  3. mark_env_reset flips reset_velocity_indicator and the next update_velocities
     zeroes velocity only for the reset envs.
  4. CUDA graph capture wrapping push_poses + update_velocities replays correctly
     when the Isaac Lab pose tensor is mutated between replays.
  5. A/B: eager vs graph replay produce bit-identical state across a mixed
     sequence of pose updates, overrides, and resets.
"""
import sys

import numpy as np
import torch
import warp as wp

sys.path.insert(0, 'src')
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel
from fabrics_sim.integration.isaac_lab import IsaacLabObjectBridge

device = 'cuda:0'
initialize_warp('0')

batch_size = 4
world_dt = 1.0 / 60.0
obj_name = 'left_wall'


def unit_cube_mesh():
    """Return (vertices, faces) for a unit cube centered at origin."""
    v = np.array([
        [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
        [-0.5, -0.5,  0.5], [0.5, -0.5,  0.5], [0.5, 0.5,  0.5], [-0.5, 0.5,  0.5],
    ], dtype=np.float32)
    f = np.array([
        [0, 2, 1], [0, 3, 2],  # bottom
        [4, 5, 6], [4, 6, 7],  # top
        [0, 1, 5], [0, 5, 4],  # front
        [2, 3, 7], [2, 7, 6],  # back
        [1, 2, 6], [1, 6, 5],  # right
        [0, 4, 7], [0, 7, 3],  # left
    ], dtype=np.int32)
    return v, f


def fresh_world():
    return WorldMeshesModel(
        batch_size=batch_size, max_objects_per_env=10, device=device,
        world_filename='kuka_allegro_boxes', world_dt=world_dt)


def fresh_env_origins():
    # Distinct per-env origins so frame conversion has something to verify
    return torch.tensor([
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [0.0, 20.0, 0.0],
        [-5.0, -5.0, 1.5],
    ], dtype=torch.float32, device=device)


# ----------------------------------------------------------------------------
# Test 1: register_override swaps mesh_ids for all envs
# ----------------------------------------------------------------------------
print("\n[Test 1] register_override through bridge")
world = fresh_world()
env_origins = fresh_env_origins()
bridge = IsaacLabObjectBridge(world, env_origins, robot_height=0.3, device=device)
slot = dict(world._object_slot_map[obj_name])[0]
original_mesh_ids = world.mesh_ids[:, slot].clone()

v, f = unit_cube_mesh()
gid = bridge.register_override(obj_name, v, f, env_ids=[1, 3])
new_mesh_id = world.geometry_registry.get_mesh_id(gid)

for env_i in range(batch_size):
    actual = world.mesh_ids[env_i, slot].item()
    if env_i in (1, 3):
        assert actual == new_mesh_id, f"env {env_i}: expected override, got {actual}"
    else:
        assert actual == original_mesh_ids[env_i].item(), f"env {env_i}: should be unchanged"
print(f"  envs [1, 3] -> {new_mesh_id}; envs [0, 2] unchanged — OK")

# ----------------------------------------------------------------------------
# Test 2: push_poses converts world frame to robot-base frame
# ----------------------------------------------------------------------------
print("\n[Test 2] push_poses: world frame -> robot-base frame conversion")
# Fresh world so Test 1's override-induced indicator state doesn't leak
world = fresh_world()
env_origins = fresh_env_origins()
bridge = IsaacLabObjectBridge(world, env_origins, robot_height=0.3, device=device)
slot = dict(world._object_slot_map[obj_name])[0]

# Construct a world-frame pose: all envs have object at world-pos (5, 5, 2) w/ identity quat
root_state_w = torch.zeros(batch_size, 7, dtype=torch.float32, device=device)
root_state_w[:, 0] = 5.0
root_state_w[:, 1] = 5.0
root_state_w[:, 2] = 2.0
root_state_w[:, 6] = 1.0  # qw=1 identity

bridge.push_poses(obj_name, root_state_w)

# Expected local pose = world_pos - env_origin, with z shifted by robot_height
for env_i in range(batch_size):
    actual = world.mesh_transforms[env_i, slot, :].detach().cpu().numpy()
    expected_pos = root_state_w[env_i, :3].cpu().numpy() - env_origins[env_i].cpu().numpy()
    expected_pos[2] -= 0.3
    assert np.allclose(actual[:3], expected_pos, atol=1e-5), \
        f"env {env_i}: expected {expected_pos}, got {actual[:3]}"
    assert np.allclose(actual[3:], [0, 0, 0, 1], atol=1e-6), \
        f"env {env_i}: quat should be identity, got {actual[3:]}"
print("  all envs: local_pos = world_pos - env_origin - (0,0,robot_height), quat preserved — OK")

# ----------------------------------------------------------------------------
# Test 3: mark_env_reset zeros velocity for the next update_velocities
# ----------------------------------------------------------------------------
print("\n[Test 3] mark_env_reset + update_velocities")
world = fresh_world()
env_origins = fresh_env_origins()
bridge = IsaacLabObjectBridge(world, env_origins, robot_height=0.3, device=device)
slot = dict(world._object_slot_map[obj_name])[0]

# Prime velocity state
root_state_w = torch.zeros(batch_size, 7, dtype=torch.float32, device=device)
root_state_w[:, 6] = 1.0
bridge.push_poses(obj_name, root_state_w)
world.update_velocities()  # first-frame init

# Push a pose change (small motion) and step again — now prev is populated
root_state_w[:, 0] = 0.01
bridge.push_poses(obj_name, root_state_w)
world.update_velocities()

# Now teleport big, mark env 0 and env 2 as reset
root_state_w[:, 0] = 100.0
bridge.push_poses(obj_name, root_state_w)
bridge.mark_env_reset([0, 2])
world.update_velocities()

for env_i in range(batch_size):
    v_linear = world.mesh_velocities[env_i, slot, :3].detach().cpu().numpy()
    if env_i in (0, 2):
        assert abs(v_linear[0]) < 1e-3, f"env {env_i} (reset): vx should be 0, got {v_linear}"
    else:
        # vx should be finite-diff of (100.0 - 0.01) / dt ≈ 5999.4
        assert v_linear[0] > 5000.0, f"env {env_i} (not reset): expected large vx, got {v_linear}"
print("  reset envs -> vel=0; non-reset -> large finite-diff — OK")

# ----------------------------------------------------------------------------
# Test 4: CUDA graph capture of push_poses + update_velocities
# ----------------------------------------------------------------------------
print("\n[Test 4] CUDA graph: push_poses + update_velocities captured together")
world = fresh_world()
env_origins = fresh_env_origins()
bridge = IsaacLabObjectBridge(world, env_origins, robot_height=0.3, device=device)
slot = dict(world._object_slot_map[obj_name])[0]

# Persistent input tensor that will be mutated between replays (simulates Isaac Lab)
root_state_w = torch.zeros(batch_size, 7, dtype=torch.float32, device=device)
root_state_w[:, 6] = 1.0

# Prime state outside capture so the first-frame branch is not captured
bridge.push_poses(obj_name, root_state_w)
world.update_velocities()
# One real motion step
root_state_w[:, 0] = 0.01
bridge.push_poses(obj_name, root_state_w)
world.update_velocities()

torch_stream = torch.cuda.Stream(device=device)
warp_stream = wp.stream_from_torch(torch_stream)

# Warm up on the capture stream
with torch.cuda.stream(torch_stream), wp.ScopedStream(warp_stream):
    for _ in range(3):
        bridge.push_poses(obj_name, root_state_w)
        world.update_velocities()
torch.cuda.synchronize()

graph = torch.cuda.CUDAGraph()
with wp.ScopedStream(warp_stream), torch.cuda.graph(graph, stream=torch_stream):
    bridge.push_poses(obj_name, root_state_w)
    world.update_velocities()


def replay():
    with torch.cuda.stream(torch_stream):
        graph.replay()
    torch.cuda.synchronize()


# Replay 1: small motion, no reset
root_state_w[:, 0] = 0.02
replay()
for env_i in range(batch_size):
    v = world.mesh_velocities[env_i, slot, :3].detach().cpu().numpy()
    expected = (0.02 - 0.01) / world_dt
    assert abs(v[0] - expected) < 1e-2, f"replay1 env {env_i}: got {v}"
print(f"  replay 1 (small motion): vx≈{(0.02-0.01)/world_dt:.3f} — OK")

# Replay 2: big teleport + mark env 1 reset outside graph, replay
root_state_w[:, 0] = 50.0
bridge.mark_env_reset([1])
replay()
v1 = world.mesh_velocities[1, slot, :3].detach().cpu().numpy()
assert abs(v1[0]) < 1e-3, f"replay2 env 1 (reset): expected 0, got {v1}"
for env_i in (0, 2, 3):
    v = world.mesh_velocities[env_i, slot, :3].detach().cpu().numpy()
    assert v[0] > 2000.0, f"replay2 env {env_i}: expected large vx, got {v}"
assert torch.all(world.reset_velocity_indicator == 0), \
    "indicator should auto-consume during graph replay"
print("  replay 2 (teleport + mark_env_reset env 1): env 1 vx=0, others huge — OK")

# ----------------------------------------------------------------------------
# Test 5: A/B — eager vs graph produce bit-identical state
# ----------------------------------------------------------------------------
print("\n[Test 5] A/B: eager vs graph replay bit-identical")

world_eager = fresh_world()
world_graph = fresh_world()
env_origins_ab = fresh_env_origins()
bridge_eager = IsaacLabObjectBridge(world_eager, env_origins_ab, 0.3, device)
bridge_graph = IsaacLabObjectBridge(world_graph, env_origins_ab, 0.3, device)

# Same override-mesh registered in both
v, f = unit_cube_mesh()
gid_e = bridge_eager.register_override(obj_name, v, f, env_ids=[0, 2])
gid_g = bridge_graph.register_override(obj_name, v, f, env_ids=[0, 2])

# Input tensor shared between both bridges' steps
root_state_ab = torch.zeros(batch_size, 7, dtype=torch.float32, device=device)
root_state_ab[:, 6] = 1.0

# Prime
bridge_eager.push_poses(obj_name, root_state_ab)
bridge_graph.push_poses(obj_name, root_state_ab)
world_eager.update_velocities()
world_graph.update_velocities()

# Capture graph
for _ in range(3):
    with torch.cuda.stream(torch_stream), wp.ScopedStream(warp_stream):
        bridge_graph.push_poses(obj_name, root_state_ab)
        world_graph.update_velocities()
torch.cuda.synchronize()

graph_ab = torch.cuda.CUDAGraph()
with wp.ScopedStream(warp_stream), torch.cuda.graph(graph_ab, stream=torch_stream):
    bridge_graph.push_poses(obj_name, root_state_ab)
    world_graph.update_velocities()


def step_both(pose_update, reset_envs=None):
    root_state_ab.copy_(pose_update)
    if reset_envs is not None:
        bridge_eager.mark_env_reset(reset_envs)
        bridge_graph.mark_env_reset(reset_envs)
    # Eager
    bridge_eager.push_poses(obj_name, root_state_ab)
    world_eager.update_velocities()
    # Graph
    with torch.cuda.stream(torch_stream):
        graph_ab.replay()
    torch.cuda.synchronize()


def make_pose(px, py, pz):
    t = torch.zeros(batch_size, 7, dtype=torch.float32, device=device)
    t[:, 0] = px
    t[:, 1] = py
    t[:, 2] = pz
    t[:, 6] = 1.0
    return t


steps = [
    (make_pose(0.1, 0.0, 0.0), None),
    (make_pose(5.0, 0.0, 0.0), None),          # bigger motion, normal finite-diff
    (make_pose(50.0, 10.0, 0.0), [1, 3]),      # teleport, mark envs 1 and 3 reset
    (make_pose(50.1, 10.0, 0.0), None),        # small motion after reset
    (make_pose(-20.0, 0.0, 5.0), [0, 1, 2, 3]),  # teleport, reset ALL envs
    (make_pose(-20.1, 0.0, 5.0), None),        # small motion after full reset
]

for i, (pose, resets) in enumerate(steps):
    step_both(pose, resets)
    diff_t = (world_eager.mesh_transforms - world_graph.mesh_transforms).abs().max().item()
    diff_p = (world_eager.mesh_transforms_prev - world_graph.mesh_transforms_prev).abs().max().item()
    diff_v = (world_eager.mesh_velocities - world_graph.mesh_velocities).abs().max().item()
    diff_i = (world_eager.reset_velocity_indicator - world_graph.reset_velocity_indicator).abs().max().item()
    assert diff_t < 1e-6, f"step {i}: transforms differ by {diff_t}"
    assert diff_p < 1e-6, f"step {i}: prev differ by {diff_p}"
    assert diff_v < 1e-6, f"step {i}: velocities differ by {diff_v}"
    assert diff_i < 1e-6, f"step {i}: indicators differ by {diff_i}"
    print(f"  step {i}: eager==graph (vel_diff={diff_v:.2e}) "
          f"{'reset=' + str(resets) if resets else ''}")

print("\nAll IsaacLabObjectBridge tests passed.")
