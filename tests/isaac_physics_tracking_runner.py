#!/usr/bin/env python3
# ruff: noqa: E402  # App bootstrapping precedes simulation imports.
"""Isaac Lab PD tracking check for fixed-base robot USDs."""

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fabrics_sim.utils.isaaclab_launcher import (
    add_fabrics_isaaclab_args,
    launch_isaaclab_app,
    physics_cfg_from_args,
    publish_single_env_clone_plan,
)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", required=True)
    parser.add_argument("--total_time", type=float, default=2.0)
    parser.add_argument("--physics_dt", type=float, default=1.0 / 240.0)
    parser.add_argument("--tracking_skip_time", type=float, default=0.5)
    parser.add_argument("--num_random_targets", type=int, default=0)
    parser.add_argument("--target_settle_time", type=float, default=0.5)
    parser.add_argument("--target_measure_time", type=float, default=0.5)
    parser.add_argument("--target_range_fraction", type=float, default=0.25)
    parser.add_argument("--max_random_delta", type=float, default=0.25)
    parser.add_argument("--random_seed", type=int, default=7)
    parser.add_argument("--max_joint_tracking_rms", type=float, default=0.02)
    parser.add_argument("--max_joint_tracking_max", type=float, default=0.10)
    parser.add_argument("--result_path", type=Path)
    # Fixed-base probe: spawn the base this high [m], then reset the root and joint state
    # num_resets times, holding the default pose for reset_steps physics steps after each.
    parser.add_argument("--base_height", type=float, default=0.0)
    parser.add_argument("--num_resets", type=int, default=0)
    parser.add_argument("--reset_steps", type=int, default=240)
    parser.add_argument("--max_root_drift", type=float, default=None)
    add_fabrics_isaaclab_args(parser)
    args = parser.parse_args()
    # The drift bound is only measured by the reset probe, and the probe is only asserted by the
    # bound: one without the other would run and exit 0 while checking nothing.
    if args.max_root_drift is not None and args.num_resets <= 0:
        parser.error("--max_root_drift needs --num_resets > 0 to measure the drift it bounds")
    if args.num_resets > 0 and args.max_root_drift is None:
        parser.error("--num_resets needs --max_root_drift to assert the drift it measures")
    return args


def _load_robot_config(robot_name):
    import yaml

    path = ROOT / "src" / "fabrics_sim" / "robot_configs" / f"{robot_name}.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["robot"]


def _default_config(config):
    import numpy as np

    if "default_config_rad" in config:
        return np.asarray(config["default_config_rad"], dtype=np.float32)
    if "default_config_deg" in config:
        return np.deg2rad(np.asarray(config["default_config_deg"], dtype=np.float32))
    raise KeyError("robot config is missing default_config_rad/default_config_deg")


def _physics_joint_defaults(config):
    default_q = _default_config(config)
    names = []
    values = []
    offset = 0
    for body_part in config["body_parts"]:
        joint_names = list(body_part.get("joint_names", []))
        count = len(joint_names)
        if offset + count > len(default_q):
            raise RuntimeError("robot config default length does not match body_part joint names")
        if body_part.get("type") != "base":
            names.extend(joint_names)
            values.extend(default_q[offset : offset + count])
        offset += count
    if offset != len(default_q):
        raise RuntimeError("robot config default length does not match body_part joint names")
    import numpy as np

    return names, np.asarray(values, dtype=np.float32)


def _articulation_root_paths(root_path):
    from isaaclab.sim.utils import get_all_matching_child_prims
    from pxr import UsdPhysics

    def has_active_articulation_root(prim):
        return prim.IsActive() and prim.HasAPI(UsdPhysics.ArticulationRootAPI)

    return [
        str(prim.GetPath())
        for prim in get_all_matching_child_prims(root_path, has_active_articulation_root)
    ]


def _dof_limits(robot, device, dof_count):
    import torch

    limits = torch.as_tensor(
        robot.data.joint_pos_limits.torch[0],
        device=device,
        dtype=torch.float32,
    )
    if limits.shape != (dof_count, 2):
        raise RuntimeError(
            f"unexpected DOF limits shape {tuple(limits.shape)}, expected ({dof_count}, 2)"
        )
    return limits[:, 0], limits[:, 1]


def _random_position_targets(
    *,
    default_target,
    public_dof_indices,
    lower,
    upper,
    num_targets,
    range_fraction,
    max_delta,
    seed,
):
    import torch

    if num_targets <= 0:
        return []

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    random_values = (
        2.0
        * torch.rand(
            (int(num_targets), int(public_dof_indices.numel())),
            generator=generator,
            dtype=torch.float32,
        )
        - 1.0
    ).to(default_target.device)

    public_lower = lower[public_dof_indices]
    public_upper = upper[public_dof_indices]
    width = public_upper - public_lower
    finite_limits = (
        torch.isfinite(public_lower)
        & torch.isfinite(public_upper)
        & (width > 1.0e-6)
        & (public_lower.abs() < 1.0e5)
        & (public_upper.abs() < 1.0e5)
    )

    default_public = default_target[0, public_dof_indices]
    amplitudes = torch.full_like(default_public, float(max_delta))
    limit_amplitudes = width.abs() * float(range_fraction)
    amplitudes = torch.where(finite_limits, torch.minimum(amplitudes, limit_amplitudes), amplitudes)

    # Keep sampled targets away from hard stops. If a default is already close
    # to a limit, clamping still produces a valid in-range target.
    margins = torch.minimum(
        width.abs() * 0.05,
        torch.full_like(width, 0.05),
    )
    clamp_lower = public_lower + margins
    clamp_upper = public_upper - margins

    targets = []
    for target_index in range(int(num_targets)):
        target = default_target.clone()
        sampled = default_public + random_values[target_index] * amplitudes
        sampled = torch.where(
            finite_limits,
            torch.minimum(torch.maximum(sampled, clamp_lower), clamp_upper),
            sampled,
        )
        target[0, public_dof_indices] = sampled
        targets.append(target)
    return targets


def _step_sim(sim, robot, *, dt):
    robot.write_data_to_sim()
    sim.step(render=False)
    robot.update(dt)


def _root_drift_across_resets(sim, robot, args, target, env_indices):
    """Largest distance [m] of the root from its default position over the reset probe, inf
    once the root position is not finite.

    Each reset writes the default root pose, zero root velocity and the default joint state,
    as an environment reset does, then holds the default joint targets.
    """
    import torch

    def as_torch(value):
        return getattr(value, "torch", value)

    default_pose = as_torch(robot.data.default_root_pose).clone()
    zero_root_velocity = torch.zeros((1, 6), device=args.device, dtype=torch.float32)
    zeros = torch.zeros_like(target)
    drift = 0.0
    for _ in range(args.num_resets):
        robot.write_root_pose_to_sim_index(root_pose=default_pose, env_ids=env_indices)
        robot.write_root_velocity_to_sim_index(
            root_velocity=zero_root_velocity, env_ids=env_indices
        )
        robot.write_joint_state_to_sim_index(position=target, velocity=zeros, env_ids=env_indices)
        for _ in range(args.reset_steps):
            robot.actuators.target_command.set_position_index(value=target, env_ids=env_indices)
            robot.actuators.target_command.set_velocity_index(value=zeros, env_ids=env_indices)
            _step_sim(sim, robot, dt=args.physics_dt)
            root_position = as_torch(robot.data.root_pos_w)[0]
            distance = float((root_position - default_pose[0, :3]).norm().item())
            # max() would drop a NaN sample and certify a simulation that blew up.
            drift = max(drift, distance if math.isfinite(distance) else math.inf)
    return drift


def main():
    args = _parse_args()
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

    simulation_app = launch_isaaclab_app(args)
    context_manager = None
    try:
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab import cloner
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg

        from fabrics_sim.utils.path_utils import get_robot_physics_profile_path
        from fabrics_sim.visualization.usd_initial_state import initial_joint_positions_from_stage

        config = _load_robot_config(args.robot)
        public_names, default_q = _physics_joint_defaults(config)
        if len(public_names) != len(default_q):
            raise RuntimeError(
                f"{args.robot}: {len(public_names)} public joints but "
                f"{len(default_q)} default positions"
            )

        robot_dir_name = config.get("viz_robot_dir_name", config["robot_dir_name"])
        fallback_name = config.get("viz_robot_name", config["robot_name"])
        usd_path, robot_name = get_robot_physics_profile_path(
            config["asset_tree"], robot_dir_name, config["robot_name"], fallback_name
        )

        sim_cfg = sim_utils.SimulationCfg(
            dt=args.physics_dt,
            device=args.device,
            physics=physics_cfg_from_args(args),
        )
        context_manager = sim_utils.build_simulation_context(
            create_new_stage=True,
            sim_cfg=sim_cfg,
            add_ground_plane=True,
            add_lighting=False,
        )
        sim = context_manager.__enter__()
        stage = sim.stage
        light_cfg = sim_utils.DomeLightCfg(intensity=1000.0)
        light_cfg.func("/World/DomeLight", light_cfg)
        stage.DefinePrim("/World/envs", "Scope")
        stage.DefinePrim("/World/envs/env_0", "Xform")
        prim_path = "/World/envs/env_0/Robot"
        spawn_cfg = sim_utils.UsdFileCfg(
            usd_path=usd_path,
            activate_contact_sensors=False,
        )
        spawn_cfg.func(prim_path, spawn_cfg)
        root_paths = _articulation_root_paths(prim_path)
        if len(root_paths) != 1:
            raise RuntimeError(
                f"{args.robot}: expected one articulation root under "
                f"{prim_path}, found {root_paths}"
            )
        articulation_root_path = root_paths[0]

        robot_cfg = ArticulationCfg(
            prim_path=articulation_root_path,
            spawn=None,
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, args.base_height),
                rot=(0.0, 0.0, 0.0, 1.0),
                joint_pos=initial_joint_positions_from_stage(stage, prim_path),
                joint_vel={".*": 0.0},
            ),
            soft_joint_pos_limit_factor=1.0,
            actuators={
                "all": ImplicitActuatorCfg(
                    joint_names_expr=[".*"],
                    stiffness=None,
                    damping=None,
                ),
            },
        )
        plan = publish_single_env_clone_plan(sim, [robot_cfg])
        robot = Articulation(robot_cfg)
        cloner.replicate(plan)
        sim.reset()
        robot.reset()

        dof_names = list(robot.joint_names)
        missing = sorted(set(public_names) - set(dof_names))
        if missing:
            raise RuntimeError(
                f"{args.robot}: config joints missing from physics USD DOFs: "
                f"{missing}; USD DOFs are {dof_names}"
            )

        public_to_default = dict(zip(public_names, default_q))
        target = torch.zeros((1, len(dof_names)), device=args.device, dtype=torch.float32)
        public_dof_indices = []
        for dof_index, dof_name in enumerate(dof_names):
            if dof_name not in public_to_default:
                continue
            target[0, dof_index] = float(public_to_default[dof_name])
            public_dof_indices.append(dof_index)
        if not public_dof_indices:
            raise RuntimeError(f"{args.robot}: no public joints matched USD DOFs")
        public_dof_indices = torch.tensor(public_dof_indices, device=args.device, dtype=torch.long)

        zeros = torch.zeros_like(target)
        env_indices = torch.tensor([0], device=args.device, dtype=torch.int32)
        robot.write_joint_state_to_sim_index(position=target, velocity=zeros, env_ids=env_indices)
        robot.actuators.target_command.set_position_index(value=target, env_ids=env_indices)
        robot.actuators.target_command.set_velocity_index(value=zeros, env_ids=env_indices)

        lower, upper = _dof_limits(robot, args.device, len(dof_names))
        random_targets = _random_position_targets(
            default_target=target,
            public_dof_indices=public_dof_indices,
            lower=lower,
            upper=upper,
            num_targets=args.num_random_targets,
            range_fraction=args.target_range_fraction,
            max_delta=args.max_random_delta,
            seed=args.random_seed,
        )

        sq_sum = 0.0
        count = 0
        max_error = 0.0
        max_by_joint = torch.zeros(
            len(public_dof_indices),
            device=args.device,
            dtype=torch.float32,
        )
        worst_target_index = 0

        def measure_error(active_target, target_index):
            nonlocal sq_sum, count, max_error, max_by_joint, worst_target_index

            q = robot.data.joint_pos
            err = (q[:, public_dof_indices] - active_target[:, public_dof_indices]).abs()
            sq_sum += float((err * err).sum().item())
            count += int(err.numel())
            err_max = float(err.max().item())
            if err_max > max_error:
                max_error = err_max
                worst_target_index = target_index
            max_by_joint = torch.maximum(max_by_joint, err[0])

        if random_targets:
            settle_steps = max(0, int(round(args.target_settle_time / args.physics_dt)))
            measure_steps = max(1, int(round(args.target_measure_time / args.physics_dt)))
            for target_index, active_target in enumerate(random_targets):
                for step_index in range(settle_steps + measure_steps):
                    robot.actuators.target_command.set_position_index(
                        value=active_target, env_ids=env_indices
                    )
                    robot.actuators.target_command.set_velocity_index(
                        value=zeros, env_ids=env_indices
                    )
                    _step_sim(sim, robot, dt=args.physics_dt)
                    if step_index >= settle_steps:
                        measure_error(active_target, target_index)
        else:
            steps = max(1, int(round(args.total_time / args.physics_dt)))
            skip_steps = max(0, int(round(args.tracking_skip_time / args.physics_dt)))
            for step_index in range(steps):
                robot.actuators.target_command.set_position_index(value=target, env_ids=env_indices)
                robot.actuators.target_command.set_velocity_index(value=zeros, env_ids=env_indices)
                _step_sim(sim, robot, dt=args.physics_dt)
                if step_index >= skip_steps:
                    measure_error(target, 0)

        root_drift = None
        if args.num_resets > 0:
            root_drift = _root_drift_across_resets(sim, robot, args, target, env_indices)
            print(
                f"[{args.robot}] fixed-base resets: root drift={root_drift:.6f} m "
                f"over {args.num_resets} resets at base height {args.base_height} m"
            )

        rms = float((sq_sum / max(count, 1)) ** 0.5)
        worst_index = int(torch.argmax(max_by_joint).item())
        worst_joint = dof_names[int(public_dof_indices[worst_index].item())]
        print(
            f"[{args.robot}] PhysX PD tracking: "
            f"rms={rms:.6f} max={max_error:.6f} "
            f"worst={worst_joint} target={worst_target_index} "
            f"usd={usd_path}"
        )
        if args.result_path is not None:
            args.result_path.parent.mkdir(parents=True, exist_ok=True)
            args.result_path.write_text(
                json.dumps(
                    {
                        "robot": args.robot,
                        "joint_rms": rms,
                        "joint_max": max_error,
                        "worst_joint": worst_joint,
                        "worst_target_index": worst_target_index,
                        "num_random_targets": int(args.num_random_targets),
                        "target_settle_time": float(args.target_settle_time),
                        "target_measure_time": float(args.target_measure_time),
                        "target_range_fraction": float(args.target_range_fraction),
                        "max_random_delta": float(args.max_random_delta),
                        "num_public_dofs": int(public_dof_indices.numel()),
                        "usd_path": str(usd_path),
                        "root_drift": root_drift,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )

        failures = []
        if rms > args.max_joint_tracking_rms:
            failures.append(f"rms {rms:.6f} > {args.max_joint_tracking_rms:.6f}")
        if max_error > args.max_joint_tracking_max:
            failures.append(f"max {max_error:.6f} > {args.max_joint_tracking_max:.6f}")
        if (
            root_drift is not None
            and args.max_root_drift is not None
            and not root_drift <= args.max_root_drift
        ):
            failures.append(f"root drift {root_drift:.6f} > {args.max_root_drift:.6f}")
        if failures:
            raise SystemExit(
                f"{args.robot} PhysX PD tracking assertion failed: " + "; ".join(failures)
            )
    except SystemExit as exc:
        if exc.code not in (None, 0):
            print(exc, file=sys.stderr, flush=True)
            os._exit(exc.code if isinstance(exc.code, int) else 1)
        raise
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        if context_manager is not None:
            context_manager.__exit__(None, None, None)
        simulation_app.close()


if __name__ == "__main__":
    main()
