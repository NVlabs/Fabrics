#!/usr/bin/env python3
"""
Bridge + fabric integration smoke test.

Wires IsaacLabObjectBridge all the way into a real kuka_allegro fabric and
runs one captured-graph step per mode. Mock RigidObject replaced by a plain
torch tensor so this test runs without a Kit runtime. Exercises:
  - candidate pool + refresh_nearest_k driving the fabric's dynamic slot band
  - world.update_velocities with the bridge-managed slots
  - fabric.set_features reading the dynamically-assigned mesh_ids, transforms,
    velocities
  - full CUDA graph capture of (refresh_nearest_k + update_velocities +
    set_features + integrator.step)

Observable sanity check: an active candidate placed near the robot base
produces a non-zero collision-induced acceleration on the nearest sphere
compared to a configuration with the candidate placed far away.
"""
import sys

import numpy as np
import torch
import warp as wp

sys.path.insert(0, 'src')
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel
from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.integrator.integrators import DisplacementIntegrator
from fabrics_sim.integration.isaac_lab import IsaacLabObjectBridge

device = 'cuda:0'
initialize_warp('0')

batch_size = 1
control_rate = 60.0
timestep = 1.0 / control_rate
robot = 'kuka_allegro'


def unit_cube():
    # 0.6m cube — big enough to cleanly intersect a robot sphere when placed
    # near the workspace. Smaller cubes can slip between spheres.
    v = np.array([
        [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
        [-0.5, -0.5,  0.5], [0.5, -0.5,  0.5], [0.5, 0.5,  0.5], [-0.5, 0.5,  0.5],
    ], dtype=np.float32) * 0.3
    f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3],
    ], dtype=np.int32)
    return v, f


# ----------------------------------------------------------------------------
# Build world with dynamic slot band + bridge + fabric
# ----------------------------------------------------------------------------
print("Building world + bridge + fabric...")
# Empty world (no YAML walls) so the dynamic cube's collision effect is the
# only variable in qdd; baseline comes from joint limits at q=0.
max_objects = 4
num_dynamic = 2
num_candidates = 4

world = WorldMeshesModel(
    batch_size=batch_size, max_objects_per_env=max_objects, device=device,
    world_filename=None, world_dt=timestep,
    num_dynamic_slots=num_dynamic)

env_origins = torch.zeros(batch_size, 3, dtype=torch.float32, device=device)
bridge = IsaacLabObjectBridge(
    world, env_origins, robot_height=0.0, device=device,
    num_candidates=num_candidates, hysteresis_radius=0.0, max_reach=0.0)

# Register candidate cubes
v, f = unit_cube()
mesh_ids = [world.geometry_registry.get_mesh_id(bridge.register_candidate(c, v, f))
            for c in range(num_candidates)]
print(f"  YAML + {num_dynamic} dynamic slots; {num_candidates} candidates registered")

# Fabric
# Note: The observation asserts below run eager; the captured-graph check
# also needs graph_capturable=True, so construct once that way.
fabric = GlobalFabric(f'{robot}.yaml', batch_size, device, timestep, graph_capturable=True)
integrator = DisplacementIntegrator(fabric)
num_joints = fabric.num_joints

# Initial state
q = torch.zeros(batch_size, num_joints, device=device)
qd = torch.zeros(batch_size, num_joints, device=device)
qdd = torch.zeros(batch_size, num_joints, device=device)

# Targets for cspace-pos mode
targets = {}
for bp in fabric.body_parts:
    targets[bp['name'] + "_cspace"] = torch.zeros(batch_size, len(bp['joint_indices']), device=device)
targets["torque"] = torch.zeros(batch_size, num_joints, device=device)
for bp in fabric.arm_parts:
    pose = fabric.get_palm_pose(q.detach(), "euler_zyx", arm_name=bp['name'])
    targets[bp['name'] + "_pose"] = pose.clone()

sphere_weights = torch.ones(batch_size, len(fabric.collision_sphere_radii), device=device)

object_ids, object_indicator, object_transforms, object_velocities = world.get_object_ids()

common_inputs = {
    'batched_cspace_position': q.detach(),
    'batched_cspace_velocity': qd.detach(),
    'object_ids': object_ids,
    'object_indicator': object_indicator,
    'object_transforms': object_transforms,
    'object_velocities': object_velocities,
    'sphere_repulsion_weights': sphere_weights,
}


# Candidate pose tensor (world-frame); mutated between graph replays to move
# dynamic obstacles around.
candidate_root_state_w = torch.zeros(num_candidates, batch_size, 7,
                                     dtype=torch.float32, device=device)
candidate_root_state_w[:, :, 6] = 1.0  # identity quat

# Place candidates far from the robot (no collision interaction)
for c in range(num_candidates):
    candidate_root_state_w[c, :, 0] = 10.0 + c  # all far away in +x


def bridge_step():
    """One step of bridge work: push candidate poses and refresh nearest-K."""
    for c in range(num_candidates):
        bridge.push_candidate_poses(c, candidate_root_state_w[c])
    bridge.refresh_nearest_k()


fabric.set_action_mode("cspace_pos")


def eager_step():
    bridge_step()
    world.update_velocities()
    fabric.set_features(targets, **common_inputs)
    q_new, qd_new, qdd_new = integrator.step(
        q.detach(), qd.detach(), qdd.detach(), timestep)
    return qdd_new.norm().item()


# ----------------------------------------------------------------------------
# Observation 1 (eager mode): bridge actually drives fabric collision response
# ----------------------------------------------------------------------------
print("\n[Observation 1] Eager mode: candidate far vs near")
for c in range(num_candidates):
    candidate_root_state_w[c, :, 0] = 100.0 + c
eager_step(); eager_step()  # prime (flush swap/vel-reset transients)
qdd_far = eager_step()
print(f"  all cands at 100m+:             |qdd|={qdd_far:.4f}")

# Place the cube next to a Kuka collision sphere at q=0.
candidate_root_state_w[0, :, 0] = 0.2
candidate_root_state_w[0, :, 1] = 0.2
candidate_root_state_w[0, :, 2] = 0.7
eager_step(); eager_step()
qdd_near = eager_step()
print(f"  cand 0 at (0.2, 0.2, 0.7):      |qdd|={qdd_near:.4f}")

assert qdd_near > qdd_far + 1e-3, (
    f"bridge failed to drive fabric collision response: near={qdd_near:.4f}, "
    f"far={qdd_far:.4f}")
# Joint-limit and other fabric terms also contribute at q=0. Disable only the
# nearby candidate and require the original acceleration to return, isolating
# the bridge's collision contribution from those unrelated terms.
bridge.set_candidate_collision_active(0, active=False)
eager_step()
eager_step()
qdd_disabled = eager_step()
assert np.isclose(qdd_disabled, qdd_far, rtol=1e-6, atol=1e-6), (
    f"disabled candidate still affects acceleration: {qdd_disabled} != {qdd_far}")
bridge.set_candidate_collision_active(0, active=True)
print("  enabled candidate changes acceleration; disabling restores baseline")

# ----------------------------------------------------------------------------
# Observation 2: captured graph of the full pipeline replays without error
# ----------------------------------------------------------------------------
print("\n[Observation 2] Capture + replay full pipeline (bridge + fabric)")
torch_stream = torch.cuda.Stream(device=device)
warp_stream = wp.stream_from_torch(torch_stream)

with torch.cuda.stream(torch_stream), wp.ScopedStream(warp_stream):
    for _ in range(3):
        bridge_step()
        world.update_velocities()
        fabric.set_features(targets, **common_inputs)
        q_new, qd_new, qdd_new = integrator.step(
            q.detach(), qd.detach(), qdd.detach(), timestep)
torch.cuda.synchronize()

graph = torch.cuda.CUDAGraph()
with wp.ScopedStream(warp_stream), torch.cuda.graph(graph, stream=torch_stream):
    bridge_step()
    world.update_velocities()
    fabric.set_features(targets, **common_inputs)
    q_new, qd_new, qdd_new = integrator.step(
        q.detach(), qd.detach(), qdd.detach(), timestep)


def replay():
    with torch.cuda.stream(torch_stream):
        graph.replay()
    torch.cuda.synchronize()


# Replay several times with pose changes; success = no error + finite qdd.
for c in range(num_candidates):
    candidate_root_state_w[c, :, 0] = 100.0 + c
replay(); replay()
qdd_graph_far = qdd_new.norm().item()

candidate_root_state_w[0, :, 0] = 0.2
candidate_root_state_w[0, :, 1] = 0.2
candidate_root_state_w[0, :, 2] = 0.7
replay(); replay()
qdd_graph_near = qdd_new.norm().item()

assert torch.isfinite(qdd_new).all(), "graph replay produced non-finite qdd"
print(f"  graph replays ran cleanly; "
      f"far |qdd|={qdd_graph_far:.4f}, near |qdd|={qdd_graph_near:.4f}")


# ----------------------------------------------------------------------------
# Sanity: which dynamic slots are active?
# ----------------------------------------------------------------------------
dyn_start = bridge._dyn_start
dyn_end = bridge._dyn_end
active_ids = world.mesh_ids[0, dyn_start:dyn_end].tolist()
print(f"\n  dynamic slot band [{dyn_start}:{dyn_end}] holds mesh ids {active_ids}")
# Candidate 0 (closest) should be in the active set
assert mesh_ids[0] in active_ids, \
    f"nearest candidate {mesh_ids[0]} missing from dynamic band {active_ids}"

print("\nBridge + fabric integration smoke test passed.")
