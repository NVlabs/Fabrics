#!/usr/bin/env python3
# ruff: noqa: E402  # App bootstrapping precedes simulation imports.
"""Isaac Lab env/cloner smoke runner for robot physics USDs.

This intentionally tests only the Isaac Lab topology used by RL-style scenes:

    /World/envs/env_0/Robot
    /World/envs/env_1/Robot
    ...

It does not construct fabrics or controllers. Use it to verify that each robot
USD can be spawned, cloned, viewed through one Articulation, and stepped without
depending on the higher-level physics example loop.
"""

import argparse
import os
import sys
import traceback

import torch
import yaml

from fabrics_sim.utils.isaaclab_launcher import (
    add_fabrics_isaaclab_args,
    launch_isaaclab_app,
    physics_cfg_from_args,
)

_launcher_parser = argparse.ArgumentParser(add_help=False)
add_fabrics_isaaclab_args(_launcher_parser)
_launcher_args, _ = _launcher_parser.parse_known_args()
_simulation_app = (
    None
    if any(arg in ("-h", "--help") for arg in sys.argv[1:])
    else launch_isaaclab_app(_launcher_args)
)

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg

from fabrics_sim.utils.path_utils import get_robot_config_path, get_robot_usd_path
from fabrics_sim.utils.usd_variants import merge_usd_variants
from fabrics_sim.visualization.isaaclab_envs import (
    replicate_cloned_env_physics,
    spawn_cloned_robot_envs,
)
from fabrics_sim.visualization.isaaclab_robot_runtime import runtime_variant_selections
from fabrics_sim.visualization.usd_initial_state import initial_joint_positions_from_stage


def _load_robot_cfg(robot):
    with open(get_robot_config_path(f"{robot}.yaml"), "r") as cfg_file:
        return yaml.safe_load(cfg_file)["robot"]


def _articulation_root_paths(stage, root_path):
    from pxr import Usd, UsdPhysics

    root_prim = stage.GetPrimAtPath(root_path)
    return [
        str(prim.GetPath())
        for prim in Usd.PrimRange(root_prim)
        if prim.IsActive() and prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]


def _run_robot(robot_name, args):
    robot_cfg = _load_robot_cfg(robot_name)
    robot_dir = robot_cfg.get("viz_robot_dir_name", robot_cfg["robot_dir_name"])
    usd_name = robot_cfg.get("viz_robot_name", robot_cfg["robot_name"])
    root_mode = args.root_mode or robot_cfg.get("root_mode", "fixed")
    if root_mode == "fixed_world":
        root_mode = "fixed"
    if root_mode == "floating":
        usd_name = robot_cfg.get("viz_floating_robot_name", usd_name)
    usd_path = get_robot_usd_path(robot_cfg["asset_tree"], robot_dir, usd_name)
    variants = runtime_variant_selections(
        usd_path,
        root_mode,
        merge_usd_variants(
            merge_usd_variants(
                robot_cfg.get("usd_variants"), robot_cfg.get("runtime_usd_variants")
            ),
            dict(args.usd_variant or []),
        ),
    )
    local_z = float(robot_cfg.get("viz_vertical_offset", 0.0))
    if root_mode == "floating":
        local_z += 0.05

    sim_cfg = sim_utils.SimulationCfg(
        dt=args.dt,
        device=args.device,
        physics=physics_cfg_from_args(args),
    )
    sim_cfg.render_interval = 1
    context = sim_utils.build_simulation_context(
        create_new_stage=True,
        sim_cfg=sim_cfg,
        add_ground_plane=args.ground,
        add_lighting=True,
    )

    with context as sim:
        stage = sim.stage
        env_info = spawn_cloned_robot_envs(
            sim,
            usd_path=usd_path,
            batch_size=args.num_envs,
            device=args.device,
            local_position=(0.0, 0.0, local_z),
            spacing=args.env_spacing,
            variants=variants,
        )

        root_paths = [
            _articulation_root_paths(stage, f"/World/envs/env_{i}/Robot")
            for i in range(args.num_envs)
        ]
        for i, paths in enumerate(root_paths):
            if len(paths) != 1:
                raise RuntimeError(
                    f"{robot_name}: expected one articulation root under "
                    f"/World/envs/env_{i}/Robot, found {paths}"
                )

        art = Articulation(
            ArticulationCfg(
                prim_path="/World/envs/env_.*/Robot",
                spawn=None,
                init_state=ArticulationCfg.InitialStateCfg(
                    pos=(0.0, 0.0, 0.0),
                    rot=(0.0, 0.0, 0.0, 1.0),
                    joint_pos=initial_joint_positions_from_stage(stage, "/World/envs/env_0/Robot"),
                    joint_vel={".*": 0.0},
                ),
                soft_joint_pos_limit_factor=1.0,
                actuators={
                    "all": ImplicitActuatorCfg(
                        joint_names_expr=[".*"],
                        stiffness=None,
                        damping=None,
                    )
                },
            )
        )
        replicate_cloned_env_physics(sim, env_info)
        sim.reset()
        art.reset()

        if args.require_all_config_joints:
            configured_joints = {
                name for part in robot_cfg["body_parts"] for name in part["joint_names"]
            }
            assert set(art.joint_names) == configured_joints

        expected_offsets = env_info.env_origins - env_info.env_origins[:1]
        torch.testing.assert_close(
            art.data.root_pos_w - art.data.root_pos_w[:1],
            expected_offsets,
            atol=1e-3,
            rtol=0.0,
        )

        target = art.data.default_joint_pos.clone()
        zero_vel = torch.zeros_like(target)
        for _ in range(args.steps):
            art.actuators.target_command.set_position_index(value=target)
            art.actuators.target_command.set_velocity_index(value=zero_vel)
            art.write_data_to_sim()
            sim.step(render=args.render)
            art.update(args.dt)

        if (
            not torch.isfinite(art.data.joint_pos).all()
            or not torch.isfinite(art.data.root_state_w).all()
        ):
            raise AssertionError(f"{robot_name}: nonfinite cloned articulation state")
        if root_mode == "fixed":
            actual_offsets = art.data.root_pos_w - art.data.root_pos_w[:1]
            torch.testing.assert_close(actual_offsets, expected_offsets, atol=1e-3, rtol=0.0)

        print(
            f"[env-spawn] {robot_name}: PASS usd={robot_dir}/{usd_name}.usd "
            f"root_mode={root_mode} envs={args.num_envs} "
            f"joints={len(art.joint_names)} roots={root_paths[0][0]}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Spawn robot USDs under /World/envs and step Articulation views."
    )
    parser.add_argument(
        "--robots",
        nargs="+",
        default=["franka"],
    )
    parser.add_argument("--num_envs", type=int, default=2)
    parser.add_argument("--env_spacing", type=float, default=3.0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--dt", type=float, default=1.0 / 240.0)
    parser.add_argument("--root_mode", choices=("fixed", "floating"), default=None)
    parser.add_argument(
        "--require_all_config_joints",
        action="store_true",
        help="Require configured joints to match the active articulation exactly (no extra mimic/wheel DOFs).",
    )
    parser.add_argument(
        "--usd_variant",
        action="append",
        nargs=2,
        metavar=("SET", "VALUE"),
        help="Override one USD variant; repeat for multiple sets. Configured selections are retained.",
    )
    parser.add_argument("--ground", action="store_true")
    parser.add_argument("--render", action="store_true")
    add_fabrics_isaaclab_args(parser)
    args = parser.parse_args()

    try:
        for robot in args.robots:
            _run_robot(robot, args)
    except Exception:
        traceback.print_exc()
        # Kit shutdown can replace a failure's exit status with zero.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    if _simulation_app is not None:
        _simulation_app.close()


if __name__ == "__main__":
    main()
