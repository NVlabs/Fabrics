#!/usr/bin/env python3
# ruff: noqa: E402  # App bootstrapping precedes simulation imports.
"""Regression runner for the analytical gravity-compensation Warp kernel."""

import argparse
import pathlib
import time

import torch
import yaml

from fabrics_sim.utils.robot_trees import robot_tree_root
from fabrics_sim.utils.warp_compat import ensure_warp_torch

ensure_warp_torch()

from fabrics_sim.visualization.gravity_compensator import GravityCompensator

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _robot_joint_names(robot_name):
    config_path = ROOT / "src" / "fabrics_sim" / "robot_configs" / f"{robot_name}.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)["robot"]

    names = []
    for part in config["body_parts"]:
        names.extend(part.get("joint_names", []))
    return names


def _time_compute(gc, q, repeat):
    # Warm up once before measuring kernel launches / CUDA scheduling.
    gc.compute(q)
    if q.is_cuda:
        torch.cuda.synchronize(q.device)
    start = time.perf_counter()
    for _ in range(repeat):
        gc.compute(q)
    if q.is_cuda:
        torch.cuda.synchronize(q.device)
    elapsed = time.perf_counter() - start
    return elapsed / float(repeat)


def _run_case(robot_name, usd_dir, usd_name, batch_size, device, benchmark_repeat):
    joint_names = _robot_joint_names(robot_name)
    usd_path = robot_tree_root(robot_name) / "USD" / usd_dir / f"{usd_name}.usd"
    if not usd_path.exists():
        raise FileNotFoundError(usd_path)

    q = torch.zeros((batch_size, len(joint_names)), device=device)
    q[1:] = torch.linspace(-0.08, 0.08, len(joint_names), device=device).unsqueeze(0)
    if batch_size > 2:
        q[2:] *= -0.5

    kwargs = dict(
        kinematics_usd_path=str(usd_path),
        num_fabric_joints=len(joint_names),
        fabric_joint_names=joint_names,
        compensated_joint_regex=".*",
        batch_size=batch_size,
        device=device,
    )
    warp_gc = GravityCompensator(**kwargs, use_warp_kernel=True)
    ref_gc = GravityCompensator(**kwargs, use_warp_kernel=False)

    tau_warp = warp_gc.compute(q)
    tau_ref = ref_gc.compute(q)
    max_err = (tau_warp - tau_ref).abs().max().item()
    print(f"[gravity-comp] {robot_name}: max_abs_err={max_err:.3e}")
    torch.testing.assert_close(tau_warp, tau_ref, atol=2.0e-4, rtol=2.0e-4)

    if benchmark_repeat > 0:
        warp_s = _time_compute(warp_gc, q, benchmark_repeat)
        ref_s = _time_compute(ref_gc, q, benchmark_repeat)
        speedup = ref_s / warp_s if warp_s > 0.0 else float("inf")
        print(
            f"[gravity-comp] {robot_name}: batch={batch_size} "
            f"warp={warp_s * 1e3:.3f} ms/call "
            f"torch_ref={ref_s * 1e3:.3f} ms/call "
            f"speedup={speedup:.2f}x"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--benchmark_repeat", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=None)
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the default gravity-comp regression")

    if args.batch_size is None:
        _run_case("franka", "franka_sim", "franka_physics", 3, args.device, args.benchmark_repeat)
        _run_case(
            "kuka_allegro",
            "kuka_allegro_sim",
            "kuka_allegro_physics",
            2,
            args.device,
            args.benchmark_repeat,
        )
    else:
        _run_case(
            "kuka_allegro",
            "kuka_allegro_sim",
            "kuka_allegro_physics",
            args.batch_size,
            args.device,
            args.benchmark_repeat,
        )
    print("[gravity-comp] PASS")


if __name__ == "__main__":
    main()
