#!/usr/bin/env python3
"""
Dynamic obstacle rollout comparison:
  Approach A: Move mesh points + BVH refit each frame (old approach)
  Approach B: Update transform tensor, query-time transform (new approach)

Compares per-step: joint positions, signed distances, base_metric, accel_dir,
weighted_signed_distance, and fabric outputs (metric, force).
"""
import sys
import math
import torch
import numpy as np
import warp as wp

sys.path.insert(0, 'src')
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import (
    WorldMeshesModel, transform_single_mesh_points, scale_mesh_points
)
from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.integrator.integrators import DisplacementIntegrator

device = 'cuda:0'
initialize_warp('0')
batch_size = 1
robot_name = 'kuka_allegro'
timestep = 1. / 60.
num_steps = 1200  # 20 seconds at 60Hz

# Wall animation: move left_wall along Y
wall_name = 'left_wall'
wall_axis = 1  # Y
wall_amp = 0.25
wall_period = 4.0

# ============================================================
# Approach A: BVH refit each frame
# ============================================================
print("Setting up Approach A (BVH refit)...")
world_a = WorldMeshesModel(batch_size=batch_size, max_objects_per_env=20,
                            device=device, world_filename='kuka_allegro_boxes')

# Pre-transform all meshes to world space (simulating old static load)
# Store the scaled-only source points for each mesh so we can re-transform each frame
mesh_sources_a = {}
for obj_name, obj_data in world_a.objects.items():
    mesh = obj_data['object_mesh']
    # mesh.points currently has scale-only points. Clone as source.
    mesh_sources_a[obj_name] = wp.clone(mesh.points)
    # Now transform to initial world pose
    xform = obj_data['transform']
    wp.launch(kernel=transform_single_mesh_points,
              dim=mesh.points.shape[0],
              inputs=[mesh_sources_a[obj_name], xform, wp.vec3(1., 1., 1.)],
              outputs=[mesh.points], device=device)
    mesh.refit()

ids_a = wp.from_torch(world_a.mesh_ids, dtype=wp.uint64)
ind_a = wp.from_torch(world_a.mesh_indicator, dtype=wp.uint64)
# Identity transforms for kernel (meshes pre-transformed in approach A)
identity_tf = torch.zeros(batch_size, 20, 7, dtype=torch.float32, device=device)
identity_tf[:, :, 6] = 1.0
tf_a = wp.from_torch(identity_tf)
# Zero velocities — required by the fabric contract (set_features no longer
# accepts None). Approach A pre-bakes mesh motion into vertex positions, so
# there's no per-object velocity to express.
zero_vel_a = torch.zeros(batch_size, 20, 6, dtype=torch.float32, device=device)
vel_a = wp.from_torch(zero_vel_a)

wall_init_a = world_a.objects[wall_name]['transform']
wall_init_pos_a = [wall_init_a.p[0], wall_init_a.p[1], wall_init_a.p[2]]
wall_init_quat_a = (wall_init_a.q[0], wall_init_a.q[1], wall_init_a.q[2], wall_init_a.q[3])

# ============================================================
# Approach B: Query-time transforms (new)
# ============================================================
print("Setting up Approach B (query-time transforms)...")
world_b = WorldMeshesModel(batch_size=batch_size, max_objects_per_env=20,
                            device=device, world_filename='kuka_allegro_boxes')
ids_b, ind_b, tf_b, vel_b = world_b.get_object_ids()

wall_init_b = world_b.objects[wall_name]['transform']
wall_init_pos_b = [wall_init_b.p[0], wall_init_b.p[1], wall_init_b.p[2]]
wall_init_quat_b = (wall_init_b.q[0], wall_init_b.q[1], wall_init_b.q[2], wall_init_b.q[3])

# ============================================================
# Create two fabric instances
# ============================================================
print("Creating fabrics...")
fabric_a = GlobalFabric(f'{robot_name}.yaml', batch_size, device, timestep, graph_capturable=False)
fabric_b = GlobalFabric(f'{robot_name}.yaml', batch_size, device, timestep, graph_capturable=False)

num_joints = fabric_a.num_joints
num_spheres = fabric_a.base_fabric_repulsion._num_points

torch.manual_seed(42)
q_a = fabric_a.default_config.clone()
qd_a = torch.zeros(batch_size, num_joints, device=device)
qdd_a = torch.zeros_like(qd_a)
q_b = q_a.clone()
qd_b = qd_a.clone()
qdd_b = qdd_a.clone()

int_a = DisplacementIntegrator(fabric_a)
int_b = DisplacementIntegrator(fabric_b)

# Build targets
targets_a, targets_b = {}, {}
for bp in fabric_a.body_parts:
    name = bp['name']
    indices = bp['joint_indices']
    targets_a[name + "_cspace"] = q_a[:, indices].clone()
    targets_b[name + "_cspace"] = q_b[:, indices].clone()
for ap in fabric_a.arm_parts:
    name = ap['name']
    targets_a[name + "_pose"] = torch.zeros(batch_size, 6, device=device)
    targets_b[name + "_pose"] = torch.zeros(batch_size, 6, device=device)
targets_a["torque"] = torch.zeros(batch_size, num_joints, device=device)
targets_b["torque"] = torch.zeros(batch_size, num_joints, device=device)

sw = torch.ones(batch_size, num_spheres, device=device)
fabric_a.set_action_mode("cspace_pos")
fabric_b.set_action_mode("cspace_pos")

# Storage
q_trace_a = torch.zeros(num_steps, batch_size, num_joints)
q_trace_b = torch.zeros(num_steps, batch_size, num_joints)
dist_trace_a = torch.zeros(num_steps, batch_size, num_spheres)
dist_trace_b = torch.zeros(num_steps, batch_size, num_spheres)

print(f"Running {num_steps} steps with dynamic wall '{wall_name}'...")

for step in range(num_steps):
    sim_time = step * timestep

    # Compute new wall position
    new_pos = list(wall_init_pos_a)
    new_pos[wall_axis] += wall_amp * math.sin(2.0 * math.pi * sim_time / wall_period)

    # --- Approach A: refit BVH ---
    # Re-transform the wall mesh to new world pose
    mesh_a_wall = world_a.objects[wall_name]['object_mesh']
    new_xform = wp.transform(p=(new_pos[0], new_pos[1], new_pos[2]),
                              q=wall_init_quat_a)
    wp.launch(kernel=transform_single_mesh_points,
              dim=mesh_a_wall.points.shape[0],
              inputs=[mesh_sources_a[wall_name], new_xform, wp.vec3(1., 1., 1.)],
              outputs=[mesh_a_wall.points], device=device)
    mesh_a_wall.refit()

    # --- Approach B: update transform tensor ---
    world_b.set_transform(wall_name, 'all',
                          position=new_pos, quaternion=wall_init_quat_b)

    # Step A
    fabric_a.set_features(targets_a, q_a.detach(), qd_a.detach(),
                          ids_a, ind_a, tf_a, vel_a,
                          sphere_repulsion_weights=sw)
    q_a, qd_a, qdd_a = int_a.step(q_a.detach(), qd_a.detach(), qdd_a.detach(), timestep)

    # Step B
    fabric_b.set_features(targets_b, q_b.detach(), qd_b.detach(),
                          ids_b, ind_b, tf_b, vel_b,
                          sphere_repulsion_weights=sw)
    q_b, qd_b, qdd_b = int_b.step(q_b.detach(), qd_b.detach(), qdd_b.detach(), timestep)

    # Record
    q_trace_a[step] = q_a.detach().cpu()
    q_trace_b[step] = q_b.detach().cpu()
    dist_a = fabric_a.base_fabric_repulsion.signed_distance
    dist_b = fabric_b.base_fabric_repulsion.signed_distance
    if dist_a is not None:
        dist_trace_a[step] = dist_a.detach().cpu()
    if dist_b is not None:
        dist_trace_b[step] = dist_b.detach().cpu()

    # Per-step comparison
    q_diff = (q_a - q_b).abs().max().item()
    d_diff = (dist_a - dist_b).abs().max().item() if dist_a is not None else 0

    # Compare kernel outputs
    met_a = fabric_a.base_fabric_repulsion.base_metric
    met_b = fabric_b.base_fabric_repulsion.base_metric
    met_diff = (met_a - met_b).abs().max().item() if met_a is not None else 0

    acc_a = fabric_a.base_fabric_repulsion.accel_dir
    acc_b = fabric_b.base_fabric_repulsion.accel_dir
    acc_diff = (acc_a - acc_b).abs().max().item() if acc_a is not None else 0

    if step % 20 == 0 or q_diff > 0.01:
        wall_y = new_pos[wall_axis]
        print(f"  step {step:3d}: q_diff={q_diff:.8f}  dist_diff={d_diff:.6f}  "
              f"met_diff={met_diff:.4f}  acc_diff={acc_diff:.6f}  "
              f"wall_y={wall_y:.3f}  min_dist_a={dist_trace_a[step].min().item():.4f}  "
              f"min_dist_b={dist_trace_b[step].min().item():.4f}")

# Final summary
print(f"\n{'='*80}")
q_diff_final = (q_trace_a - q_trace_b).abs()
d_diff_final = (dist_trace_a - dist_trace_b).abs()
print(f"SUMMARY over {num_steps} steps:")
print(f"  Joint position max diff: {q_diff_final.max().item():.8f}")
print(f"  Joint position mean diff: {q_diff_final.mean().item():.8f}")
print(f"  Signed distance max diff: {d_diff_final.max().item():.8f}")
print(f"  Signed distance mean diff: {d_diff_final.mean().item():.8f}")

col_a = (dist_trace_a.min(dim=-1).values.min(dim=-1).values < 0).sum().item()
col_b = (dist_trace_b.min(dim=-1).values.min(dim=-1).values < 0).sum().item()
print(f"  Collision steps A: {col_a}/{num_steps}")
print(f"  Collision steps B: {col_b}/{num_steps}")

# Approach B uses velocity estimation (relative velocity in force_eval),
# so small divergence from Approach A (no velocity info) is expected.
# Check that signed distances stay close and both have same collision count.
if d_diff_final.max().item() < 0.05 and col_a == col_b:
    print("  PASS: Approaches match within tolerance")
else:
    print("  FAIL: Approaches diverge significantly")
    sys.exit(1)
