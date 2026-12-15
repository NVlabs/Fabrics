#!/usr/bin/env python3
"""
Test reset_velocity_indicator semantics in WorldMeshesModel.

Verifies:
  1. First-frame init: velocity is zero regardless of indicator.
  2. Teleport without indicator: finite-diff produces large velocity (expected).
  3. Teleport with indicator=1 (per env/slot): that slot's velocity is zero.
     Non-reset envs still see the normal finite-diff velocity.
  4. Indicator auto-zeroes after a single update_velocities call.
  5. CUDA graph capture of update_velocities works across replays
     with different indicator values written outside the graph.
"""
import sys

import torch
import warp as wp

sys.path.insert(0, 'src')
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel

device = 'cuda:0'
initialize_warp('0')

batch_size = 4
world_dt = 1.0 / 60.0
world = WorldMeshesModel(
    batch_size=batch_size,
    max_objects_per_env=10,
    device=device,
    world_filename='kuka_allegro_boxes',
    world_dt=world_dt,
)

obj_name = 'left_wall'
slot = world._object_slot_map[obj_name][0][1]
print(f"Testing with object '{obj_name}' at slot {slot}")


def teleport_all_envs(position):
    """Move object to `position` in every env, using the public set_transform API."""
    for env_i in range(batch_size):
        world.set_transform(obj_name, env_i, position=position, quaternion=[0.0, 0.0, 0.0, 1.0])


def vel_at(env_i):
    return world.mesh_velocities[env_i, slot, :3].detach().cpu().numpy()


# ----------------------------------------------------------------------------
# Test 1: First-frame init produces zero velocity regardless of indicator
# ----------------------------------------------------------------------------
print("\n[Test 1] First-frame init")
world.reset_velocity_indicator[:] = 1.0  # shouldn't matter on first frame
world.update_velocities()
assert torch.all(world.mesh_velocities == 0), "first frame should have zero velocity"
assert torch.all(world.reset_velocity_indicator == 0), "indicator should be zeroed after init"
print("  OK")

# ----------------------------------------------------------------------------
# Test 2: Teleport without indicator -> large velocity (finite-diff)
# ----------------------------------------------------------------------------
print("\n[Test 2] Teleport without indicator")
initial_pos = [p.item() for p in world.mesh_transforms[0, slot, :3]]
new_pos = [initial_pos[0] + 10.0, initial_pos[1], initial_pos[2]]
teleport_all_envs(new_pos)
world.update_velocities()
expected_vx = 10.0 / world_dt
for env_i in range(batch_size):
    v = vel_at(env_i)
    assert abs(v[0] - expected_vx) < 1e-2, f"env {env_i}: expected vx≈{expected_vx}, got {v}"
print(f"  all envs got vx≈{expected_vx:.1f} as expected")

# ----------------------------------------------------------------------------
# Test 3: Teleport with indicator=1 for some envs -> those get zero velocity
# ----------------------------------------------------------------------------
print("\n[Test 3] Teleport with indicator=1 for env 0 and env 2 only")
new_pos = [new_pos[0] + 5.0, new_pos[1], new_pos[2]]
teleport_all_envs(new_pos)
world.reset_velocity_indicator[0, slot] = 1.0
world.reset_velocity_indicator[2, slot] = 1.0
world.update_velocities()
expected_vx = 5.0 / world_dt
v0, v1, v2, v3 = vel_at(0), vel_at(1), vel_at(2), vel_at(3)
assert abs(v0[0]) < 1e-3, f"env 0 should have zero vx (indicator=1), got {v0}"
assert abs(v1[0] - expected_vx) < 1e-2, f"env 1 should have vx≈{expected_vx}, got {v1}"
assert abs(v2[0]) < 1e-3, f"env 2 should have zero vx (indicator=1), got {v2}"
assert abs(v3[0] - expected_vx) < 1e-2, f"env 3 should have vx≈{expected_vx}, got {v3}"
print(f"  env 0,2 vx≈0 (reset); env 1,3 vx≈{expected_vx:.1f} (normal)")

# ----------------------------------------------------------------------------
# Test 4: Indicator was auto-zeroed, so next teleport produces normal velocity
# ----------------------------------------------------------------------------
print("\n[Test 4] Indicator auto-zero: next step uses normal finite-diff")
assert torch.all(world.reset_velocity_indicator == 0), "indicator should be zero after step"
new_pos = [new_pos[0] + 2.0, new_pos[1], new_pos[2]]
teleport_all_envs(new_pos)
world.update_velocities()
expected_vx = 2.0 / world_dt
for env_i in range(batch_size):
    v = vel_at(env_i)
    assert abs(v[0] - expected_vx) < 1e-2, f"env {env_i}: expected vx≈{expected_vx}, got {v}"
print(f"  all envs got vx≈{expected_vx:.1f} — indicator did not stick")

# ----------------------------------------------------------------------------
# Test 5: CUDA graph capture + replay with different indicator values
# ----------------------------------------------------------------------------
print("\n[Test 5] CUDA graph capture of update_velocities")

# Fresh world so we don't carry weird state
world = WorldMeshesModel(
    batch_size=batch_size, max_objects_per_env=10, device=device,
    world_filename='kuka_allegro_boxes', world_dt=world_dt)
slot = world._object_slot_map[obj_name][0][1]

# Initialize velocity state outside capture (first-frame branch is not captured)
world.update_velocities()

# Also do a couple of real steps so _velocity_initialized is True and the
# non-init code path is what gets captured on subsequent calls.
teleport_all_envs([1.0, 0.0, 0.0])
world.update_velocities()

torch_stream = torch.cuda.Stream(device=device)
warp_stream = wp.stream_from_torch(torch_stream)

# Warm up on the capture stream
with torch.cuda.stream(torch_stream), wp.ScopedStream(warp_stream):
    for _ in range(3):
        world.update_velocities()
torch.cuda.synchronize()

graph = torch.cuda.CUDAGraph()
with wp.ScopedStream(warp_stream), torch.cuda.graph(graph, stream=torch_stream):
    world.update_velocities()

def replay_graph():
    with torch.cuda.stream(torch_stream):
        graph.replay()
    torch.cuda.synchronize()

# Replay 1: teleport without indicator -> large velocity
teleport_all_envs([11.0, 0.0, 0.0])
replay_graph()
for env_i in range(batch_size):
    v = vel_at(env_i)
    assert abs(v[0] - 10.0 / world_dt) < 1e-2, f"replay1 env {env_i}: got {v}"
print("  replay 1 (no indicator): large velocity for all envs — OK")

# Replay 2: teleport with indicator=1 for env 1 only -> env 1 zero, others large
teleport_all_envs([21.0, 0.0, 0.0])
world.reset_velocity_indicator[1, slot] = 1.0
replay_graph()
v1 = vel_at(1)
assert abs(v1[0]) < 1e-3, f"replay2 env 1 should be zero, got {v1}"
for env_i in (0, 2, 3):
    v = vel_at(env_i)
    assert abs(v[0] - 10.0 / world_dt) < 1e-2, f"replay2 env {env_i}: got {v}"
assert torch.all(world.reset_velocity_indicator == 0), \
    "indicator should be zero after replay (auto-consume even under graph)"
print("  replay 2 (indicator env 1): env 1 zero, others large — OK")
print("  indicator auto-consumed under graph replay — OK")

# Replay 3: no teleport, no indicator -> zero velocity everywhere (steady state)
replay_graph()
for env_i in range(batch_size):
    v = vel_at(env_i)
    assert abs(v[0]) < 1e-3, f"replay3 env {env_i} should be zero, got {v}"
print("  replay 3 (steady state): zero velocity everywhere — OK")

# ----------------------------------------------------------------------------
# Test 6: Head-to-head A/B — eager vs graph-replay produce bit-close outputs
# Two fresh worlds, identical pose sequence, identical indicator sequence.
# One runs eager update_velocities, one runs captured graph replay.
# Diff their mesh_velocities tensors after each step.
# ----------------------------------------------------------------------------
print("\n[Test 6] A/B: eager vs graph replay produce identical outputs")

def fresh_world():
    w = WorldMeshesModel(
        batch_size=batch_size, max_objects_per_env=10, device=device,
        world_filename='kuka_allegro_boxes', world_dt=world_dt)
    w.update_velocities()  # first-frame init
    return w

world_eager = fresh_world()
world_graph = fresh_world()
slot_e = world_eager._object_slot_map[obj_name][0][1]
slot_g = world_graph._object_slot_map[obj_name][0][1]
assert slot_e == slot_g, "slot layout must match across identical world configs"

# Capture a graph on world_graph
for _ in range(3):
    with torch.cuda.stream(torch_stream), wp.ScopedStream(warp_stream):
        world_graph.update_velocities()
torch.cuda.synchronize()

graph_ab = torch.cuda.CUDAGraph()
with wp.ScopedStream(warp_stream), torch.cuda.graph(graph_ab, stream=torch_stream):
    world_graph.update_velocities()

# Sequence of (pose, indicator[env,slot]) per step. Mix of teleports, motion,
# different indicator patterns — hit a variety of code paths.
steps = [
    ([1.0, 0.0, 0.0],  None),            # small motion, no reset
    ([50.0, 0.0, 0.0], [0, 2]),          # big teleport, reset env 0 and 2
    ([50.1, 0.1, 0.0], None),            # small motion after reset
    ([50.2, 0.2, 0.0], [1]),             # reset env 1 only
    ([100.0, 5.0, 1.0], [0, 1, 2, 3]),   # big teleport, reset all envs
    ([100.1, 5.1, 1.0], None),           # small motion after full reset
]

for step_i, (pos, reset_envs) in enumerate(steps):
    # Apply identical state to both worlds
    for env_i in range(batch_size):
        world_eager.set_transform(obj_name, env_i, position=pos, quaternion=[0.0, 0.0, 0.0, 1.0])
        world_graph.set_transform(obj_name, env_i, position=pos, quaternion=[0.0, 0.0, 0.0, 1.0])
    if reset_envs is not None:
        for env_i in reset_envs:
            world_eager.reset_velocity_indicator[env_i, slot_e] = 1.0
            world_graph.reset_velocity_indicator[env_i, slot_g] = 1.0

    # Eager path
    world_eager.update_velocities()
    # Graph replay
    with torch.cuda.stream(torch_stream):
        graph_ab.replay()
    torch.cuda.synchronize()

    diff_v = (world_eager.mesh_velocities - world_graph.mesh_velocities).abs().max().item()
    diff_p = (world_eager.mesh_transforms_prev - world_graph.mesh_transforms_prev).abs().max().item()
    diff_i = (world_eager.reset_velocity_indicator - world_graph.reset_velocity_indicator).abs().max().item()
    assert diff_v < 1e-6, f"step {step_i}: velocities differ by {diff_v}"
    assert diff_p < 1e-6, f"step {step_i}: prev-transforms differ by {diff_p}"
    assert diff_i < 1e-6, f"step {step_i}: indicators differ by {diff_i}"
    print(f"  step {step_i}: eager==graph (vel_diff={diff_v:.2e}, prev_diff={diff_p:.2e})")

print("  A/B match across all steps — OK")

print("\nAll reset_velocity_indicator tests passed.")
