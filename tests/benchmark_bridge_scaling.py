#!/usr/bin/env python3
"""
Scaling benchmark for IsaacLabObjectBridge + fabric.

Mimics an RL training setup: many parallel envs, each with a pool of candidate
objects (shared geometry, per-env poses), nearest-K selection feeding the
fabric's dynamic slot band, full pipeline captured into a CUDA graph.

Verifies:
  - the captured graph builds and replays at each scale
  - step rate scales sensibly with batch size
  - GPU memory stays bounded
  - |qdd| is non-zero for envs whose close candidate is inside the workspace
    (sanity check that the bridge still drives collision response at scale)

Usage:
    python tests/benchmark_bridge_scaling.py
    python tests/benchmark_bridge_scaling.py --batch_sizes 1 64 256 512 1024
"""
import argparse
import sys
import time

import numpy as np
import torch
import warp as wp

sys.path.insert(0, 'src')
from fabrics_sim.utils.utils import initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel
from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.integrator.integrators import DisplacementIntegrator
from fabrics_sim.integration.isaac_lab import IsaacLabObjectBridge


def unit_cube():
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


def run_one(batch_size, num_candidates, num_dynamic_slots, num_steps, device,
            robot='kuka_allegro', use_loop=False):
    result = {
        'batch_size': batch_size,
        'num_candidates': num_candidates,
        'num_dynamic_slots': num_dynamic_slots,
    }

    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated() / 1024**2
    t0 = time.time()

    timestep = 1.0 / 60.0
    world = WorldMeshesModel(
        batch_size=batch_size, max_objects_per_env=num_dynamic_slots + 2,
        device=device, world_filename=None, world_dt=timestep,
        num_dynamic_slots=num_dynamic_slots)
    env_origins = torch.zeros(batch_size, 3, dtype=torch.float32, device=device)
    bridge = IsaacLabObjectBridge(
        world, env_origins, robot_height=0.0, device=device,
        num_candidates=num_candidates, hysteresis_radius=0.1, max_reach=2.0)

    # Shared cube geometry across all envs (registry dedups internally only for
    # trimesh registrations... actually register_from_trimesh doesn't dedup, but
    # register_candidate with same (v,f) produces one geom per call. We register
    # once and then re-use the same mesh_id across candidate slots by writing
    # the int into candidate_mesh_ids directly. For the benchmark we just call
    # register_candidate per slot — BVH count = num_candidates, small and fine).
    v, f = unit_cube()
    for c in range(num_candidates):
        bridge.register_candidate(c, v, f)

    fabric = GlobalFabric(f'{robot}.yaml', batch_size, device, timestep, graph_capturable=True)
    integrator = DisplacementIntegrator(fabric)
    nj = fabric.num_joints
    q = torch.zeros(batch_size, nj, device=device)
    qd = torch.zeros(batch_size, nj, device=device)
    qdd = torch.zeros(batch_size, nj, device=device)

    targets = {}
    for bp in fabric.body_parts:
        targets[bp['name'] + '_cspace'] = torch.zeros(
            batch_size, len(bp['joint_indices']), device=device)
    targets['torque'] = torch.zeros(batch_size, nj, device=device)
    for bp in fabric.arm_parts:
        pose = fabric.get_palm_pose(q.detach(), 'euler_zyx', arm_name=bp['name'])
        targets[bp['name'] + '_pose'] = pose.clone()

    sphere_weights = torch.ones(batch_size, len(fabric.collision_sphere_radii), device=device)
    oi, oind, otf, ovel = world.get_object_ids()
    common_inputs = {
        'batched_cspace_position': q.detach(),
        'batched_cspace_velocity': qd.detach(),
        'object_ids': oi, 'object_indicator': oind,
        'object_transforms': otf, 'object_velocities': ovel,
        'sphere_repulsion_weights': sphere_weights,
    }

    # Candidate world-frame poses: per-env random positions in a small cube
    # around the robot workspace. Seeded so results are reproducible.
    torch.manual_seed(0)
    candidate_root_state_w = torch.zeros(
        num_candidates, batch_size, 7, dtype=torch.float32, device=device)
    candidate_root_state_w[:, :, 6] = 1.0
    # x,y uniform in [-1, 1]; z uniform in [0, 1.5]; gives a mix of in-reach and far
    candidate_root_state_w[:, :, 0].uniform_(-1.0, 1.0)
    candidate_root_state_w[:, :, 1].uniform_(-1.0, 1.0)
    candidate_root_state_w[:, :, 2].uniform_(0.0, 1.5)

    fabric.set_action_mode('cspace_pos')

    # Pre-allocated (B, C, 7) input tensor for the batched push; reshape
    # candidate_root_state_w from (C, B, 7) to (B, C, 7) once, outside the
    # hot path. Mutate this tensor between replays to change candidate poses.
    cand_input_BC7 = candidate_root_state_w.transpose(0, 1).contiguous()

    if use_loop:
        def bridge_step():
            for c in range(num_candidates):
                bridge.push_candidate_poses(c, candidate_root_state_w[c])
            bridge.refresh_nearest_k()
    else:
        def bridge_step():
            bridge.push_all_candidate_poses(cand_input_BC7)
            bridge.refresh_nearest_k()

    # Prime + warmup
    for _ in range(3):
        bridge_step()
        world.update_velocities()
        fabric.set_features(targets, **common_inputs)
        q_new, qd_new, qdd_new = integrator.step(
            q.detach(), qd.detach(), qdd.detach(), timestep)

    mem_setup = torch.cuda.memory_allocated() / 1024**2
    setup_time = time.time() - t0
    result['setup_s'] = setup_time
    result['mem_setup_mb'] = mem_setup - mem_before

    # Capture
    torch_stream = torch.cuda.Stream(device=device)
    warp_stream = wp.stream_from_torch(torch_stream)
    try:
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
        result['graph_capture'] = 'OK'
    except Exception as e:
        result['graph_capture'] = f'FAIL: {type(e).__name__}: {str(e)[:100]}'
        return result

    # Time replays
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(num_steps):
        with torch.cuda.stream(torch_stream):
            graph.replay()
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    result['replay_s'] = elapsed
    result['hz'] = num_steps / elapsed
    result['env_step_hz'] = (num_steps * batch_size) / elapsed

    mem_peak = torch.cuda.max_memory_allocated() / 1024**2
    result['mem_peak_mb'] = mem_peak

    # Sanity: qdd should be non-zero somewhere (envs with in-reach candidates)
    qdd_mag = qdd_new.norm(dim=1)  # per-env |qdd|
    result['qdd_max'] = qdd_mag.max().item()
    result['qdd_mean'] = qdd_mag.mean().item()
    result['qdd_nonzero_frac'] = (qdd_mag > 0.1).float().mean().item()

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_sizes', type=int, nargs='+',
                        default=[1, 64, 256, 512, 1024])
    parser.add_argument('--num_candidates', type=int, default=20)
    parser.add_argument('--num_dynamic_slots', type=int, default=5)
    parser.add_argument('--num_steps', type=int, default=200)
    parser.add_argument('--robot', default='kuka_allegro')
    parser.add_argument('--use_loop', action='store_true',
                        help='Use per-candidate push_candidate_poses loop instead '
                             'of batched push_all_candidate_poses.')
    args = parser.parse_args()

    initialize_warp('0')
    device = 'cuda:0'

    print(f"{'batch':>6}  {'cand':>4}  {'K':>3}  "
          f"{'setup_s':>8}  {'mem_MB':>8}  {'graph':>6}  "
          f"{'step_Hz':>9}  {'envHz':>11}  "
          f"{'|qdd|max':>9}  {'|qdd|mean':>10}  {'act':>5}")
    print('-' * 120)

    for b in args.batch_sizes:
        try:
            r = run_one(
                batch_size=b,
                num_candidates=args.num_candidates,
                num_dynamic_slots=args.num_dynamic_slots,
                num_steps=args.num_steps,
                device=device,
                robot=args.robot,
                use_loop=args.use_loop,
            )
        except torch.cuda.OutOfMemoryError as e:
            print(f"{b:>6}  {args.num_candidates:>4}  {args.num_dynamic_slots:>3}  "
                  f"  OOM: {str(e)[:80]}")
            torch.cuda.empty_cache()
            continue
        except Exception as e:
            print(f"{b:>6}  {args.num_candidates:>4}  {args.num_dynamic_slots:>3}  "
                  f"  ERR: {type(e).__name__}: {str(e)[:80]}")
            torch.cuda.empty_cache()
            continue
        if r.get('graph_capture', '').startswith('FAIL'):
            print(f"{r['batch_size']:>6}  {r['num_candidates']:>4}  "
                  f"{r['num_dynamic_slots']:>3}  {r.get('setup_s', -1):>8.2f}  "
                  f"{r.get('mem_setup_mb', -1):>8.1f}  "
                  f"{r.get('graph_capture', '?')[:40]}")
            continue
        print(f"{r['batch_size']:>6}  {r['num_candidates']:>4}  "
              f"{r['num_dynamic_slots']:>3}  {r['setup_s']:>8.2f}  "
              f"{r['mem_peak_mb']:>8.1f}  {r['graph_capture']:>6}  "
              f"{r['hz']:>9.1f}  {r['env_step_hz']:>11.0f}  "
              f"{r['qdd_max']:>9.3f}  {r['qdd_mean']:>10.3f}  "
              f"{r['qdd_nonzero_frac']:>5.2f}")
        # Force-clean between runs so the next allocation starts fresh
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
