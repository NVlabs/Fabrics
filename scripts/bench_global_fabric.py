"""Benchmark captured GlobalFabric replay latency, throughput and Torch memory.

Run without Isaac Sim using robot assets from the selected checkout:

    python scripts/bench_global_fabric.py --batch 4096 --iters 300
    python scripts/bench_global_fabric.py --robot franka.yaml --batch 4096

Each replay evaluates one fabric/integrator step at the same input state. This
isolates compute cost; it excludes physics, rendering, state feedback and target
updates. Multiply latency by the number of fabric evaluations per control tick
when comparing with examples that use decimated integration.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.integrator.integrators import DisplacementIntegrator
from fabrics_sim.utils.utils import capture_fabric, initialize_warp
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--robot", default="kuka_allegro.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Write measurements as JSON.")
    args = parser.parse_args()
    if min(args.batch, args.iters, args.warmup, args.trials) < 1:
        parser.error("batch, iters, warmup and trials must be positive")
    if torch.device(args.device).type != "cuda":
        parser.error("CUDA graph replay requires a CUDA device")
    return args


def main() -> None:
    args = parse_args()
    device = args.device
    dt = 1.0 / 60.0
    torch.cuda.set_device(device)
    initialize_warp(str(torch.cuda.current_device()))
    torch.cuda.reset_peak_memory_stats(device)

    fabric = GlobalFabric(
        args.robot,
        args.batch,
        device,
        dt,
        graph_capturable=True,
    )
    fabric.set_action_mode("arm_pose_other_cspace_pos")
    world = WorldMeshesModel(
        batch_size=args.batch, max_objects_per_env=20, device=device, world_dict={}
    )
    object_ids, object_indicator, object_transforms, object_velocities = world.get_object_ids()

    n = fabric.num_joints
    q = fabric.default_config.clone()
    qd = torch.zeros(args.batch, n, device=device)
    qdd = torch.zeros_like(qd)
    targets = {}
    for bp in fabric.arm_parts:
        targets[bp["name"] + "_cspace"] = fabric.default_config[:, bp["joint_indices"]].clone()
        targets[bp["name"] + "_pose"] = torch.zeros(args.batch, 6, device=device)
    for bp in fabric.cspace_parts:
        targets[bp["name"] + "_cspace"] = fabric.default_config[:, bp["joint_indices"]].clone()
    targets["torque"] = torch.zeros(args.batch, n, device=device)
    common = dict(
        batched_cspace_position=q.detach(),
        batched_cspace_velocity=qd.detach(),
        object_ids=object_ids,
        object_indicator=object_indicator,
        object_transforms=object_transforms,
        object_velocities=object_velocities,
        sphere_repulsion_weights=fabric.create_sphere_repulsion_weights(),
        cspace_damping_gain=torch.ones(args.batch, 1, device=device),
        energy_target=torch.zeros(args.batch, device=device),
    )
    graph, q_new, qd_new, qdd_new = capture_fabric(
        fabric,
        q,
        qd,
        qdd,
        dt,
        DisplacementIntegrator(fabric),
        {"targets": targets, "common_inputs": common},
        device,
    )
    for _ in range(args.warmup):
        graph.replay()
    torch.cuda.synchronize(device)
    trial_ms = []
    for trial in range(args.trials):
        start = time.perf_counter()
        for _ in range(args.iters):
            graph.replay()
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - start) / args.iters * 1e3
        trial_ms.append(ms)
        print(f"trial={trial + 1} fabric step: {ms:.3f} ms/replay", flush=True)

    if not all(bool(torch.isfinite(value).all()) for value in (q_new, qd_new, qdd_new)):
        raise RuntimeError("Captured fabric replay produced non-finite outputs")
    ms = statistics.median(trial_ms)
    result = {
        "robot": args.robot,
        "batch": args.batch,
        "joints": n,
        "device": device,
        "gpu": torch.cuda.get_device_name(device),
        "iters": args.iters,
        "warmup": args.warmup,
        "trial_ms": trial_ms,
        "median_ms_per_replay": ms,
        "env_steps_per_second": args.batch / ms * 1e3,
        "peak_torch_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "outputs_finite": True,
        "fixed_input_state": True,
        "fabric_evaluations_per_replay": 1,
        "physics": False,
        "viewer": False,
    }
    print(json.dumps(result, indent=2), flush=True)
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
