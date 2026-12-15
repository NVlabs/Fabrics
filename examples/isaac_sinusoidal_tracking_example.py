#!/usr/bin/env python3
# ruff: noqa: E402  # App bootstrapping precedes simulation imports.
"""Isaac Lab sinusoidal PD tracking check.

By default, this script holds all other joints at the robot default
configuration, drives one selected joint with a sinusoidal position target, and
measures PhysX position tracking error. Pass --multi_joint to drive all
selected joints together for coupled PD tuning.
"""

import argparse
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

from fabrics_sim.visualization.usd_initial_state import (
    initial_joint_positions_from_stage as _initial_joint_positions_from_stage,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fabrics_sim.utils.isaaclab_launcher import (
    add_fabrics_isaaclab_args,
    launch_isaaclab_app,
    physics_cfg_from_args,
    uses_visualizer,
)
from fabrics_sim.utils.usd_variants import merge_usd_variants
from fabrics_sim.visualization.isaaclab_envs import (
    articulation_root_paths,
    replicate_cloned_env_physics,
    spawn_cloned_robot_envs,
)
from fabrics_sim.visualization.isaaclab_robot_runtime import runtime_variant_selections

LIMIT_CYCLES = 2.0
DEFAULT_AMPLITUDE_FRACTION = 1.0


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", required=True)
    parser.add_argument(
        "--usd_variant",
        action="append",
        nargs=2,
        metavar=("SET", "VALUE"),
        help="Override one USD variant; repeat for multiple sets. Configured selections are retained.",
    )
    parser.add_argument(
        "--num_envs",
        "--batch_size",
        dest="num_envs",
        type=int,
        default=1,
        help="Number of cloned envs / batched samples.",
    )
    parser.add_argument(
        "--env_spacing",
        type=float,
        default=3.0,
        help="Isaac Lab grid spacing between cloned env origins. Used when --num_envs > 1.",
    )
    parser.add_argument("--physics_dt", type=float, default=1.0 / 60.0)
    parser.add_argument(
        "--measure_fps",
        action="store_true",
        help="Report end-to-end loop throughput, including "
        "target generation, gravity FF, simulation "
        "stepping, and rendering if enabled.",
    )
    parser.add_argument(
        "--no_ground_plane", action="store_true", help="Do not add the default ground plane."
    )
    parser.add_argument(
        "--ground_plane",
        action="store_true",
        help="Force a ground plane even in fixed-base mode. "
        "By default, fixed-base joint-isolation sweeps "
        "run without ground contact.",
    )
    parser.add_argument(
        "--disable_gravity",
        action="store_true",
        help="Zero scene gravity for the run. The sinusoidal "
        "sweep isolates each joint's DRIVE gains; a robot "
        "that runs gravity-on at runtime (relying on an "
        "analytical gravity feedforward the raw-PD runner "
        "does not apply) would otherwise "
        "sag/diverge under uncompensated gravity. Matches "
        "the gravity-off convention of the other robots.",
    )
    parser.add_argument(
        "--gravity_comp",
        action="store_true",
        help="Apply analytical gravity-feedforward torque each "
        "step using the selected physics USD source.",
    )
    parser.add_argument(
        "--gravity_comp_scale",
        type=float,
        default=None,
        help="Scale analytical gravity-feedforward torque. "
        "Only used with --gravity_comp. Defaults to the "
        "robot config's gravity_comp_scale, or 1.0.",
    )
    parser.add_argument(
        "--gravity_comp_joint_regex",
        default=None,
        help="Only apply analytical gravity-feedforward to "
        "DOFs whose names match this regex. Defaults to "
        "'.*' for every mapped DOF.",
    )
    parser.add_argument(
        "--spawn_height",
        type=float,
        default=None,
        help="World z offset applied to the referenced robot "
        "before physics initialization. Defaults to "
        "the robot config's viz_vertical_offset.",
    )
    parser.add_argument(
        "--drive_gain",
        action="append",
        nargs=3,
        metavar=("JOINT_REGEX", "STIFFNESS", "DAMPING"),
        default=None,
        help="Override PD drive gains on matching DOFs "
        "(per-radian, Isaac Lab convention), applied "
        "over the USD-authored values. Repeatable; "
        "later entries win on overlap. The PD tuning "
        "knob for --target_cache replays.",
    )
    parser.add_argument(
        "--effort_scale",
        type=float,
        default=1.0,
        help="Scale implicit-drive max force after "
        "articulation initialization. Default 1 keeps "
        "the USD-authored effort limits unchanged.",
    )
    parser.add_argument("--warmup_time", type=float, default=0.25)
    parser.add_argument("--duration_per_joint", type=float, default=4.0)
    parser.add_argument(
        "--frequency",
        type=float,
        default=None,
        help="Sinusoid frequency in Hz. Defaults to two cycles over --duration_per_joint.",
    )
    parser.add_argument(
        "--amplitude_fraction",
        type=float,
        default=None,
        help="Sinusoid amplitude as a fraction of the joint "
        "distance from the default pose to the nearest "
        f"limit. Defaults to {DEFAULT_AMPLITUDE_FRACTION:g}. "
        "Values < 1 shrink the sweep; values > 1 "
        "intentionally command past the nearest limit and "
        "are clamped before being sent to PhysX.",
    )
    parser.add_argument(
        "--sine_center",
        choices=("default", "midpoint"),
        default="default",
        help="Center the sinusoid at the authored default "
        "joint target or at the middle of each joint's "
        "finite limits. midpoint is useful for testing "
        "one-sided hand joints whose default is at a "
        "limit.",
    )
    parser.add_argument(
        "--target_cache",
        type=Path,
        default=None,
        help="Replay a fabric joint target cache produced by "
        "a fabric example instead of generating sine "
        "targets.",
    )
    parser.add_argument(
        "--target_cache_max_steps",
        type=int,
        default=None,
        help="Optional maximum number of cached target steps to replay.",
    )
    parser.add_argument("--max_joint_tracking_rms", type=float, default=None)
    parser.add_argument("--max_joint_tracking_max", type=float, default=None)
    parser.add_argument(
        "--max_commanded_joint_max",
        type=float,
        default=None,
        help="Optional max allowed error over the full "
        "commanded joint target vector. This catches "
        "side-effect motion while one joint is being "
        "exercised.",
    )
    parser.add_argument(
        "--max_passive_joint_max",
        type=float,
        default=None,
        help="Optional max allowed motion/error on joints not currently being commanded.",
    )
    parser.add_argument(
        "--joint_regex", default=None, help="Only test DOFs whose names match this regex."
    )
    parser.add_argument(
        "--passive_watch_regex",
        default=None,
        help="Also report passive motion for DOFs matching "
        "this regex while another joint is commanded.",
    )
    parser.add_argument("--max_joints", type=int, default=None)
    parser.add_argument(
        "--base_mode",
        choices=("fixed", "floating"),
        default="fixed",
        help="baseFixture variant to select before physics "
        "init (the USD toolchain authors fixed/floating). "
        "'fixed' pins the base for clean joint tracking; "
        "no-op on legacy assets without the variant.",
    )
    parser.add_argument(
        "--require_all_config_joints",
        action="store_true",
        help="Fail if config joints are missing from the USD DOF list.",
    )
    parser.add_argument(
        "--velocity_targets",
        action="store_true",
        help="Also send the analytic sinusoidal velocity "
        "target. Default is position-only tracking.",
    )
    parser.add_argument(
        "--multi_joint",
        action="store_true",
        help="Drive all selected joints at the same time for "
        "one sinusoidal sweep. Default behavior keeps "
        "the original one-joint-at-a-time isolation "
        "sweep.",
    )
    parser.add_argument(
        "--multi_joint_phase",
        choices=("staggered", "alternating", "in_phase"),
        default="staggered",
        help="Phase layout used by --multi_joint. staggered "
        "spreads phases over one cycle, alternating uses "
        "0/pi pairs, and in_phase moves every selected "
        "joint together.",
    )
    parser.add_argument(
        "--gains",
        choices=("default", "high_pd"),
        default="default",
        help="Which physics profile to auto-resolve when "
        "--usd_robot_name is not given: 'default' picks "
        "<robot>_physics[_tuned].usd; 'high_pd' picks "
        "<robot>_physics_high_pd.usd if present.",
    )
    parser.add_argument(
        "--usd_robot_dir_name", default=None, help="Override the USD robot directory."
    )
    parser.add_argument(
        "--usd_robot_name",
        default=None,
        help="Explicit USD robot name (no extension); bypasses physics-profile auto-resolution.",
    )
    parser.add_argument("--result_path", type=Path)
    add_fabrics_isaaclab_args(parser)
    return parser.parse_args()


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


def _select_base_fixture(stage, prim_path, mode):
    """Select the `baseFixture` variant (fixed/floating) on the referenced robot.

    Returns the active selection, or None if the asset has no such variant set
    (legacy assets). This is the real fixed/floating mechanism: Isaac 6.0 has no
    usable physxArticulation:fixBase schema attr, so the fixed variant composes a
    world PhysicsFixedJoint. ArticulationRootAPI stays on the pinned link; the
    world joint is only the pin.
    """
    prim = stage.GetPrimAtPath(prim_path)
    vset = prim.GetVariantSets().GetVariantSet("baseFixture")
    if not vset.GetVariantNames():
        return None
    vset.SetVariantSelection(mode)
    return vset.GetVariantSelection()


def _clamp(value, lower, upper):
    if lower is not None:
        value = max(value, lower)
    if upper is not None:
        value = min(value, upper)
    return value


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


def _data_tensor(value, device):
    import torch

    if hasattr(value, "torch"):
        value = value.torch
    return torch.as_tensor(value, device=device, dtype=torch.float32)


def _limit_sine_profile(lower, upper, amplitude_fraction=DEFAULT_AMPLITUDE_FRACTION):
    lower_f = float(lower.item())
    upper_f = float(upper.item())
    finite = (
        math.isfinite(lower_f)
        and math.isfinite(upper_f)
        and upper_f > lower_f
        and abs(lower_f) < 1.0e5
        and abs(upper_f) < 1.0e5
    )
    if not finite:
        return None

    width = upper_f - lower_f
    if width <= 0.0:
        return None
    center = 0.5 * (lower_f + upper_f)
    half_range = 0.5 * width
    return {
        "center": center,
        "half_range": half_range,
        "amplitude": half_range * amplitude_fraction,
        "lower": lower_f,
        "upper": upper_f,
    }


def _sine_center(default_value, profile, center_mode):
    if center_mode == "midpoint":
        return float(profile["center"])
    return float(default_value)


def _single_joint_sine_parameters(
    default_value: float, profile: dict[str, float], center_mode: str, amplitude_fraction: float
) -> tuple[float, float, float, float]:
    center = _sine_center(default_value, profile, center_mode)
    nearest_limit = min(
        max(0.0, center - profile["lower"]),
        max(0.0, profile["upper"] - center),
    )
    amplitude = nearest_limit * amplitude_fraction
    start = _clamp(default_value, center - amplitude, center + amplitude)
    phase = math.asin(_clamp((start - center) / amplitude, -1.0, 1.0)) if amplitude else 0.0
    return center, amplitude, phase, start


def _select_joint_indices(dof_names, public_names, joint_regex, max_joints):
    public_set = set(public_names)
    pattern = re.compile(joint_regex) if joint_regex else None
    selected = []
    for dof_index, dof_name in enumerate(dof_names):
        if dof_name not in public_set:
            continue
        if pattern and not pattern.search(dof_name):
            continue
        selected.append(dof_index)
        if max_joints is not None and len(selected) >= int(max_joints):
            break
    return selected


def _step_sim(sim, robot, *, render, dt):
    robot.write_data_to_sim()
    sim.step(render=False)
    robot.update(dt)
    if render:
        sim.render()


def main():
    args = _parse_args()
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

    use_viz = uses_visualizer(args)
    simulation_app = launch_isaaclab_app(args)
    context_manager = None
    try:
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg

        from fabrics_sim.utils.path_utils import (
            get_robot_physics_profile_path,
            get_robot_usd_path,
        )

        config = _load_robot_config(args.robot)
        public_names, default_q_public = _physics_joint_defaults(config)
        if len(public_names) != len(default_q_public):
            raise RuntimeError(
                f"{args.robot}: {len(public_names)} public joints but "
                f"{len(default_q_public)} default positions"
            )

        robot_dir_name = args.usd_robot_dir_name or config.get(
            "viz_robot_dir_name", config["robot_dir_name"]
        )
        if args.usd_robot_name:
            robot_name = args.usd_robot_name
            usd_path = get_robot_usd_path(config["asset_tree"], robot_dir_name, robot_name)
        else:
            fallback_name = config.get("viz_robot_name", config["robot_name"])
            usd_path, robot_name = get_robot_physics_profile_path(
                config["asset_tree"],
                robot_dir_name,
                config["robot_name"],
                fallback_name,
                prefer_high_pd=args.gains == "high_pd",
            )
            if args.gains == "high_pd" and not robot_name.endswith("_high_pd"):
                print(
                    "[sinusoidal] no high_pd physics profile found; "
                    "falling back to the standard physics profile",
                    flush=True,
                )
            print(f"[sinusoidal] auto-resolved USD -> {usd_path}", flush=True)

        variants = runtime_variant_selections(
            str(usd_path),
            args.base_mode,
            merge_usd_variants(
                merge_usd_variants(config.get("usd_variants"), config.get("runtime_usd_variants")),
                dict(args.usd_variant or []),
            ),
        )
        gravity_comp = None
        gravity_comp_scale = float(
            args.gravity_comp_scale
            if args.gravity_comp_scale is not None
            else config.get("gravity_comp_scale", 1.0)
        )
        gravity_comp_joint_regex = (
            args.gravity_comp_joint_regex if args.gravity_comp_joint_regex is not None else ".*"
        )
        if args.gravity_comp:
            from fabrics_sim.visualization.gravity_compensator import GravityCompensator

            print(f"[sinusoidal] gravity FF USD -> {usd_path}", flush=True)
            gravity_comp = GravityCompensator(
                kinematics_usd_path=str(usd_path),
                num_fabric_joints=len(public_names),
                fabric_joint_names=list(public_names),
                base_joint_indices=(),
                compensated_joint_regex=gravity_comp_joint_regex,
                base_fixture_variant=args.base_mode,
                usd_variants=variants,
                batch_size=args.num_envs,
                device=args.device,
            )
            print(f"[sinusoidal] gravity FF initialized (scale={gravity_comp_scale:g})", flush=True)

        print("[sinusoidal] creating Isaac Lab simulation context", flush=True)
        sim_cfg = sim_utils.SimulationCfg(
            dt=args.physics_dt,
            device=args.device,
            physics=physics_cfg_from_args(args),
        )
        if args.disable_gravity:
            sim_cfg.gravity = (0.0, 0.0, 0.0)
            print("[sinusoidal] gravity disabled (isolating drive gains)", flush=True)
        add_ground_plane = args.ground_plane or (
            not args.no_ground_plane and args.base_mode == "floating"
        )
        context_manager = sim_utils.build_simulation_context(
            create_new_stage=True,
            sim_cfg=sim_cfg,
            add_ground_plane=add_ground_plane,
            add_lighting=False,
        )
        sim = context_manager.__enter__()
        print("[sinusoidal] simulation context ready", flush=True)
        stage = sim.stage
        light_cfg = sim_utils.DomeLightCfg(intensity=1000.0)
        light_cfg.func("/World/DomeLight", light_cfg)
        spawn_height = args.spawn_height
        if spawn_height is None:
            spawn_height = float(config.get("viz_vertical_offset", 0.0))
            print(f"[sinusoidal] spawn height -> {spawn_height:.6f}", flush=True)

        print(f"[sinusoidal] spawning USD -> {usd_path}", flush=True)
        env_info = spawn_cloned_robot_envs(
            sim,
            usd_path=usd_path,
            batch_size=args.num_envs,
            device=args.device,
            local_position=(0.0, 0.0, float(spawn_height)),
            spacing=float(args.env_spacing),
            variants=variants,
        )
        if args.num_envs > 1:
            print(
                f"[sinusoidal] cloned envs={args.num_envs} "
                f"env_spacing={args.env_spacing:g} "
                f"origins={env_info.env_origins.detach().cpu().tolist()}",
                flush=True,
            )
        prim_path = env_info.source_robot_path
        selected_mode = _select_base_fixture(stage, env_info.source_robot_path, args.base_mode)
        if selected_mode is None:
            print(
                f"[sinusoidal] {args.robot}: no baseFixture variant; using "
                f"the asset's authored base",
                flush=True,
            )
        else:
            print(f"[sinusoidal] baseFixture variant -> {selected_mode}", flush=True)

        root_paths_by_env = [
            articulation_root_paths(
                stage,
                f"/World/envs/env_{i}/Robot",
                preferred_leaf_name=(
                    "base_fixture_world_joint" if selected_mode == "fixed" else None
                ),
            )
            for i in range(args.num_envs)
        ]
        for env_id, root_paths in enumerate(root_paths_by_env):
            if len(root_paths) != 1:
                raise RuntimeError(
                    f"{args.robot}: expected one articulation root under "
                    f"/World/envs/env_{env_id}/Robot, found {root_paths}"
                )
        articulation_root_path = root_paths_by_env[0][0]
        print(f"[sinusoidal] articulation root -> {articulation_root_path}", flush=True)

        source_root_prefix = "/World/envs/env_0/Robot"
        if not articulation_root_path.startswith(source_root_prefix):
            raise RuntimeError(
                f"{args.robot}: articulation root {articulation_root_path} "
                f"is not under {source_root_prefix}"
            )
        articulation_root_suffix = articulation_root_path[len(source_root_prefix) :]
        view_prim_paths_expr = env_info.articulation_prim_path
        public_to_default = dict(zip(public_names, default_q_public))
        initial_joint_pos = _initial_joint_positions_from_stage(stage, prim_path, public_to_default)

        robot_cfg = ArticulationCfg(
            prim_path=view_prim_paths_expr,
            articulation_root_prim_path=articulation_root_suffix,
            spawn=None,
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.0),
                rot=(0.0, 0.0, 0.0, 1.0),
                joint_pos=initial_joint_pos,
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
        robot = Articulation(robot_cfg)
        replicate_cloned_env_physics(sim, env_info)
        sim.reset()
        robot.reset()

        dof_names = list(robot.joint_names)
        missing = sorted(set(public_names) - set(dof_names))
        if missing:
            raise RuntimeError(
                f"{args.robot}: config joints missing from physics USD DOFs: {missing}; "
                f"USD DOFs are {dof_names}"
            )

        default_target = torch.zeros(
            (args.num_envs, len(dof_names)), device=args.device, dtype=torch.float32
        )
        for dof_index, dof_name in enumerate(dof_names):
            default_value = initial_joint_pos.get(
                f"^{re.escape(dof_name)}$",
                float(public_to_default.get(dof_name, 0.0)),
            )
            default_target[:, dof_index] = float(default_value)

        # Gravity feedforward: use the same physics USD that the
        # articulation is tracking, then scatter by joint name into the public
        # config order.
        _gc_dof = _gc_fab = None
        if gravity_comp is not None:
            _pairs = [
                (j, list(public_names).index(n))
                for j, n in enumerate(dof_names)
                if n in public_names
            ]
            if gravity_comp_joint_regex:
                _gc_apply_pattern = re.compile(gravity_comp_joint_regex)
                _pairs = [(j, f) for j, f in _pairs if _gc_apply_pattern.search(dof_names[j])]
            _gc_dof = torch.tensor([j for j, _ in _pairs], device=args.device, dtype=torch.long)
            _gc_fab = torch.tensor([f for _, f in _pairs], device=args.device, dtype=torch.long)
            print(
                f"[sinusoidal] gravity compensation ENABLED "
                f"({len(_pairs)} joints mapped, FF from physics profile)",
                flush=True,
            )

        def _apply_gravity_ff():
            """Compute analytical gravity FF (fabric order) and set it as joint
            effort (DOF order). No-op when gravity comp is disabled."""
            if gravity_comp is None:
                return
            q_dof = _data_tensor(robot.data.joint_pos, args.device)
            q_fab = torch.zeros(
                (args.num_envs, len(public_names)), device=args.device, dtype=torch.float32
            )
            q_fab[:, _gc_fab] = q_dof[:, _gc_dof].to(torch.float32)
            tau_fab = gravity_comp.compute(q_fab)
            tau_fab.mul_(gravity_comp_scale)
            tau_dof = torch.zeros(
                (args.num_envs, len(dof_names)), device=args.device, dtype=torch.float32
            )
            tau_dof[:, _gc_dof] = tau_fab[:, _gc_fab]
            robot.actuators.target_command.set_effort_index(value=tau_dof, env_ids=env_indices)

        selection_joint_regex = args.joint_regex
        if selection_joint_regex is None and args.gravity_comp:
            selection_joint_regex = gravity_comp_joint_regex
            print(
                "[sinusoidal] --gravity_comp default joint selection -> "
                "full-body gravity-compensated sweep. Pass --joint_regex "
                "to narrow the exercised joints.",
                flush=True,
            )
        selected_indices = _select_joint_indices(
            dof_names, public_names, selection_joint_regex, args.max_joints
        )
        if not selected_indices:
            raise RuntimeError(
                f"{args.robot}: no matching joints selected from USD DOFs {dof_names}"
            )

        env_indices = torch.arange(args.num_envs, device=args.device, dtype=torch.int32)
        zeros = torch.zeros_like(default_target)
        robot.write_joint_state_to_sim_index(
            position=default_target, velocity=zeros, env_ids=env_indices
        )
        robot.actuators.target_command.set_position_index(value=default_target, env_ids=env_indices)
        robot.actuators.target_command.set_velocity_index(value=zeros, env_ids=env_indices)
        if args.effort_scale != 1.0:
            effort_limits = robot.data.joint_effort_limits.torch.clone()
            robot.write_joint_effort_limit_to_sim_index(
                limits=effort_limits * float(args.effort_scale),
                env_ids=env_indices,
                full_data=True,
            )
            print(
                f"[sinusoidal] drive maxForce scaled by {args.effort_scale:g}x",
                flush=True,
            )
        if args.drive_gain:
            for joint_regex, stiffness_str, damping_str in args.drive_gain:
                pattern = re.compile(joint_regex)
                joint_ids = [i for i, name in enumerate(dof_names) if pattern.search(name)]
                if not joint_ids:
                    raise SystemExit(
                        f"--drive_gain {joint_regex!r} matches no DOFs; available: {dof_names}"
                    )
                robot.write_joint_stiffness_to_sim_index(
                    stiffness=float(stiffness_str), joint_ids=joint_ids, env_ids=env_indices
                )
                robot.write_joint_damping_to_sim_index(
                    damping=float(damping_str), joint_ids=joint_ids, env_ids=env_indices
                )
                print(
                    f"[sinusoidal] drive gains {joint_regex!r} -> "
                    f"k={float(stiffness_str):g} d={float(damping_str):g} on "
                    f"{[dof_names[i] for i in joint_ids]}",
                    flush=True,
                )
        lower, upper = _dof_limits(robot, args.device, len(dof_names))
        warmup_steps = max(0, int(round(args.warmup_time / args.physics_dt)))
        measure_steps = max(1, int(round(args.duration_per_joint / args.physics_dt)))
        if args.duration_per_joint <= 0.0:
            raise SystemExit(
                f"--duration_per_joint must be positive, got {args.duration_per_joint}"
            )
        frequency = (
            float(args.frequency)
            if args.frequency is not None
            else LIMIT_CYCLES / float(args.duration_per_joint)
        )
        cycles = frequency * float(args.duration_per_joint)
        omega = 2.0 * math.pi * frequency

        results = []
        failures = []
        all_joint_indices = torch.arange(len(dof_names), device=args.device, dtype=torch.long)
        measured_steps = 0
        fps_start = time.perf_counter()

        if args.target_cache is not None:
            cache = torch.load(args.target_cache, map_location=args.device)
            cache_names = list(cache["joint_names"])
            q_cache = torch.as_tensor(cache["q"], device=args.device, dtype=torch.float32)
            if q_cache.ndim == 2:
                q_cache = q_cache.unsqueeze(1)
            if q_cache.ndim != 3:
                raise RuntimeError(
                    f"target cache q must have shape [steps,batch,joints] "
                    f"or [steps,joints], got {tuple(q_cache.shape)}"
                )
            qd_cache_raw = cache.get("qd")
            if qd_cache_raw is None:
                qd_cache = torch.zeros_like(q_cache)
            else:
                qd_cache = torch.as_tensor(qd_cache_raw, device=args.device, dtype=torch.float32)
                if qd_cache.ndim == 2:
                    qd_cache = qd_cache.unsqueeze(1)
                if qd_cache.shape != q_cache.shape:
                    raise RuntimeError(
                        f"target cache qd shape {tuple(qd_cache.shape)} "
                        f"does not match q shape {tuple(q_cache.shape)}"
                    )

            cache_batch = int(q_cache.shape[1])
            if cache_batch == 1 and args.num_envs > 1:
                q_cache = q_cache.expand(-1, args.num_envs, -1)
                qd_cache = qd_cache.expand(-1, args.num_envs, -1)
            elif cache_batch != args.num_envs:
                raise RuntimeError(
                    f"target cache batch {cache_batch} does not match --num_envs {args.num_envs}"
                )

            cache_name_to_index = {name: i for i, name in enumerate(cache_names)}
            replay_pairs = [
                (int(dof_index), cache_name_to_index[dof_names[dof_index]])
                for dof_index in selected_indices
                if dof_names[dof_index] in cache_name_to_index
            ]
            if not replay_pairs:
                raise RuntimeError(
                    f"No selected PhysX DOFs matched cache joints from {args.target_cache}"
                )
            replay_dof_indices = torch.tensor(
                [d for d, _ in replay_pairs],
                device=args.device,
                dtype=torch.long,
            )
            replay_cache_indices = torch.tensor(
                [c for _, c in replay_pairs],
                device=args.device,
                dtype=torch.long,
            )
            replay_names = [dof_names[d] for d, _ in replay_pairs]
            replay_steps = int(q_cache.shape[0])
            if args.target_cache_max_steps is not None:
                replay_steps = min(replay_steps, int(args.target_cache_max_steps))
            if replay_steps <= 0:
                raise RuntimeError("target cache contains no replay steps")
            cache_dt = float(cache.get("dt", args.physics_dt))
            replay_substeps = max(1, int(round(cache_dt / float(args.physics_dt))))

            print(
                f"[sinusoidal] replaying fabric target cache "
                f"{args.target_cache} steps={replay_steps} "
                f"joints={len(replay_pairs)} "
                f"cache_dt={cache_dt:.6f}s "
                f"physics_substeps_per_target={replay_substeps} "
                f"velocity_targets={bool(args.velocity_targets)}",
                flush=True,
            )

            first_target = default_target.clone()
            first_target[:, replay_dof_indices] = q_cache[0, :, replay_cache_indices]
            ramp_start = _data_tensor(robot.data.joint_pos, args.device).clone()
            robot.actuators.target_command.set_velocity_index(value=zeros, env_ids=env_indices)
            for warmup_index in range(warmup_steps):
                alpha = float(warmup_index + 1) / float(max(warmup_steps, 1))
                ramp_target = ramp_start + (first_target - ramp_start) * alpha
                robot.actuators.target_command.set_position_index(
                    value=ramp_target, env_ids=env_indices
                )
                robot.actuators.target_command.set_velocity_index(value=zeros, env_ids=env_indices)
                _apply_gravity_ff()
                _step_sim(sim, robot, render=use_viz, dt=args.physics_dt)
                measured_steps += 1

            num_active = int(replay_dof_indices.numel())
            active_sq_sum = torch.zeros(num_active, device=args.device)
            active_count = torch.zeros(num_active, device=args.device)
            active_max = torch.zeros(num_active, device=args.device)
            active_vel_sq_sum = torch.zeros(num_active, device=args.device)
            active_vel_count = torch.zeros(num_active, device=args.device)
            active_vel_max = torch.zeros(num_active, device=args.device)
            actual_min = torch.full((num_active,), float("inf"), device=args.device)
            actual_max = torch.full((num_active,), float("-inf"), device=args.device)
            target_min = torch.full((num_active,), float("inf"), device=args.device)
            target_max = torch.full((num_active,), float("-inf"), device=args.device)
            commanded_sq_sum = 0.0
            commanded_count = 0
            commanded_max = 0.0
            commanded_worst = None
            passive_max = 0.0
            passive_worst = None
            passive_watch_max = 0.0
            passive_watch_worst = None
            replay_set = set(int(idx) for idx in replay_dof_indices.tolist())
            passive_indices = torch.tensor(
                [idx for idx in range(len(dof_names)) if idx not in replay_set],
                device=args.device,
                dtype=torch.long,
            )
            passive_watch_indices = torch.empty(0, device=args.device, dtype=torch.long)
            if args.passive_watch_regex:
                passive_watch_pattern = re.compile(args.passive_watch_regex)
                passive_watch_indices = torch.tensor(
                    [
                        int(idx)
                        for idx in passive_indices.tolist()
                        if passive_watch_pattern.search(dof_names[int(idx)])
                    ],
                    device=args.device,
                    dtype=torch.long,
                )

            target = default_target.clone()
            velocity_target = zeros.clone()
            for step_index in range(replay_steps):
                target.copy_(default_target)
                target[:, replay_dof_indices] = q_cache[step_index, :, replay_cache_indices]
                velocity_target.zero_()
                if args.velocity_targets:
                    velocity_target[:, replay_dof_indices] = qd_cache[
                        step_index, :, replay_cache_indices
                    ]

                robot.actuators.target_command.set_position_index(value=target, env_ids=env_indices)
                robot.actuators.target_command.set_velocity_index(
                    value=velocity_target, env_ids=env_indices
                )
                for _substep in range(replay_substeps):
                    _apply_gravity_ff()
                    _step_sim(sim, robot, render=use_viz, dt=args.physics_dt)
                    measured_steps += 1

                    q = _data_tensor(robot.data.joint_pos, args.device)
                    qd = _data_tensor(robot.data.joint_vel, args.device)
                    active_q = q[:, replay_dof_indices]
                    active_qd = qd[:, replay_dof_indices]
                    active_target = target[:, replay_dof_indices]
                    active_velocity_target = velocity_target[:, replay_dof_indices]
                    active_err = (active_q - active_target).abs()
                    active_vel_err = (active_qd - active_velocity_target).abs()
                    active_sq_sum += (active_err * active_err).sum(dim=0)
                    active_count += active_err.shape[0]
                    active_max = torch.maximum(active_max, active_err.max(dim=0).values)
                    active_vel_sq_sum += (active_vel_err * active_vel_err).sum(dim=0)
                    active_vel_count += active_vel_err.shape[0]
                    active_vel_max = torch.maximum(active_vel_max, active_vel_err.max(dim=0).values)
                    actual_min = torch.minimum(actual_min, active_q.min(dim=0).values)
                    actual_max = torch.maximum(actual_max, active_q.max(dim=0).values)
                    target_min = torch.minimum(target_min, active_target.min(dim=0).values)
                    target_max = torch.maximum(target_max, active_target.max(dim=0).values)

                    commanded_err = (q - target).abs()
                    step_command_max, step_command_arg = commanded_err.reshape(-1).max(dim=0)
                    commanded_sq_sum += float((commanded_err * commanded_err).sum().item())
                    commanded_count += int(commanded_err.numel())
                    if float(step_command_max.item()) > commanded_max:
                        commanded_max = float(step_command_max.item())
                        commanded_worst = dof_names[int(step_command_arg.item()) % len(dof_names)]

                    if passive_indices.numel() > 0:
                        passive_err = (
                            q[:, passive_indices] - default_target[:, passive_indices]
                        ).abs()
                        step_passive_max, step_passive_arg = passive_err.reshape(-1).max(dim=0)
                        if float(step_passive_max.item()) > passive_max:
                            passive_max = float(step_passive_max.item())
                            passive_worst = dof_names[
                                int(
                                    passive_indices[
                                        int(step_passive_arg.item()) % passive_indices.numel()
                                    ].item()
                                )
                            ]
                    if passive_watch_indices.numel() > 0:
                        passive_watch_err = (
                            q[:, passive_watch_indices] - default_target[:, passive_watch_indices]
                        ).abs()
                        step_watch_max, step_watch_arg = passive_watch_err.reshape(-1).max(dim=0)
                        if float(step_watch_max.item()) > passive_watch_max:
                            passive_watch_max = float(step_watch_max.item())
                            passive_watch_worst = dof_names[
                                int(
                                    passive_watch_indices[
                                        int(step_watch_arg.item()) % passive_watch_indices.numel()
                                    ].item()
                                )
                            ]

            active_rms = torch.sqrt(active_sq_sum / torch.clamp(active_count, min=1.0))
            active_vel_rms = torch.sqrt(active_vel_sq_sum / torch.clamp(active_vel_count, min=1.0))
            overshoot = torch.maximum(
                torch.clamp(actual_max - target_max, min=0.0),
                torch.clamp(target_min - actual_min, min=0.0),
            )
            commanded_rms = math.sqrt(commanded_sq_sum / max(commanded_count, 1))
            worst_rms, worst_rms_arg = active_rms.max(dim=0)
            worst_max, worst_max_arg = active_max.max(dim=0)
            worst_vel_rms, worst_vel_rms_arg = active_vel_rms.max(dim=0)
            worst_vel_max, worst_vel_max_arg = active_vel_max.max(dim=0)
            print(
                "[sinusoidal] target_cache "
                f"joints={num_active} steps={replay_steps} "
                f"rms_worst={worst_rms.item():.6f} "
                f"rms_worst_joint={replay_names[int(worst_rms_arg.item())]} "
                f"max_worst={worst_max.item():.6f} "
                f"max_worst_joint={replay_names[int(worst_max_arg.item())]} "
                f"vel_rms_worst={worst_vel_rms.item():.6f} "
                f"vel_rms_worst_joint={replay_names[int(worst_vel_rms_arg.item())]} "
                f"vel_max_worst={worst_vel_max.item():.6f} "
                f"vel_max_worst_joint={replay_names[int(worst_vel_max_arg.item())]} "
                f"commanded_rms={commanded_rms:.6f} "
                f"commanded_max={commanded_max:.6f} "
                f"commanded_worst={commanded_worst} "
                f"passive_max={passive_max:.6f} "
                f"passive_worst={passive_worst} "
                f"passive_watch_max={passive_watch_max:.6f} "
                f"passive_watch_worst={passive_watch_worst}",
                flush=True,
            )

            for local_i, name in enumerate(replay_names):
                result = {
                    "mode": "target_cache",
                    "joint": name,
                    "dof_index": int(replay_dof_indices[local_i].item()),
                    "cache_index": int(replay_cache_indices[local_i].item()),
                    "steps": int(replay_steps),
                    "rms": float(active_rms[local_i].item()),
                    "max": float(active_max[local_i].item()),
                    "vel_rms": float(active_vel_rms[local_i].item()),
                    "vel_max": float(active_vel_max[local_i].item()),
                    "overshoot": float(overshoot[local_i].item()),
                    "actual_min": float(actual_min[local_i].item()),
                    "actual_max": float(actual_max[local_i].item()),
                    "target_min": float(target_min[local_i].item()),
                    "target_max": float(target_max[local_i].item()),
                    "target_span": float(target_max[local_i].item() - target_min[local_i].item()),
                    "commanded_rms": float(commanded_rms),
                    "commanded_max": float(commanded_max),
                    "commanded_worst": commanded_worst,
                    "passive_max": float(passive_max),
                    "passive_worst": passive_worst,
                    "passive_watch_max": float(passive_watch_max),
                    "passive_watch_worst": passive_watch_worst,
                }
                results.append(result)
                joint_failures = []
                if (
                    args.max_joint_tracking_rms is not None
                    and result["rms"] > args.max_joint_tracking_rms
                ):
                    joint_failures.append(
                        f"rms {result['rms']:.6f} > {args.max_joint_tracking_rms:.6f}"
                    )
                if (
                    args.max_joint_tracking_max is not None
                    and result["max"] > args.max_joint_tracking_max
                ):
                    joint_failures.append(
                        f"max {result['max']:.6f} > {args.max_joint_tracking_max:.6f}"
                    )
                if (
                    args.max_commanded_joint_max is not None
                    and commanded_max > args.max_commanded_joint_max
                ):
                    joint_failures.append(
                        f"commanded_max {commanded_max:.6f} > {args.max_commanded_joint_max:.6f}"
                    )
                if (
                    args.max_passive_joint_max is not None
                    and passive_max > args.max_passive_joint_max
                ):
                    joint_failures.append(
                        f"passive_max {passive_max:.6f} > {args.max_passive_joint_max:.6f}"
                    )
                if joint_failures:
                    failures.append(f"{name}: " + "; ".join(joint_failures))

            final_q = _data_tensor(robot.data.joint_pos, args.device)
            final_target = target
            final_err = (final_q - final_target).abs()
            final_error_max_tensor, final_error_arg = final_err.reshape(-1).max(dim=0)
            final_error_max = float(final_error_max_tensor.item())
            final_worst = dof_names[int(final_error_arg.item()) % max(len(dof_names), 1)]
            summary = {
                "robot": args.robot,
                "mode": "target_cache",
                "target_cache": str(args.target_cache),
                "cache_dt": cache_dt,
                "physics_substeps_per_target": int(replay_substeps),
                "usd_path": str(usd_path),
                "physics_dt": float(args.physics_dt),
                "warmup_time": float(args.warmup_time),
                "ground_plane": bool(add_ground_plane),
                "spawn_height": float(spawn_height),
                "velocity_targets": bool(args.velocity_targets),
                "joint_regex": selection_joint_regex,
                "base_mode": str(args.base_mode),
                "articulation_root_path": str(articulation_root_path),
                "view_prim_paths_expr": str(view_prim_paths_expr),
                "effort_scale": float(args.effort_scale),
                "num_tested_joints": len(results),
                "num_envs": int(args.num_envs),
                "env_spacing": float(args.env_spacing),
                "env_origins": env_info.env_origins.detach().cpu().tolist(),
                "final_target_error_max": final_error_max,
                "final_target_worst": final_worst,
                "results": results,
                "failures": failures,
            }
            if args.result_path is not None:
                args.result_path.parent.mkdir(parents=True, exist_ok=True)
                args.result_path.write_text(
                    json.dumps(summary, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            if failures:
                raise SystemExit(
                    "Target-cache PD tracking assertion failed: " + " | ".join(failures)
                )
            worst = max(results, key=lambda item: item["max"])
            print(
                f"[sinusoidal] DONE robot={args.robot} mode=target_cache "
                f"joints={len(results)} worst={worst['joint']} "
                f"rms={worst['rms']:.6f} max={worst['max']:.6f} "
                f"final_target_error_max={final_error_max:.6f} "
                f"final_target_worst={final_worst} usd={usd_path}",
                flush=True,
            )
            if args.measure_fps:
                elapsed = max(time.perf_counter() - fps_start, 1.0e-9)
                env_steps = measured_steps * args.num_envs
                print(
                    f"[fps] sinusoidal fps={env_steps / elapsed:.2f} "
                    f"env_steps={env_steps} control_steps={measured_steps} "
                    f"num_envs={args.num_envs} "
                    f"wallclock={elapsed:.3f}s "
                    f"control_fps={measured_steps / elapsed:.2f}",
                    flush=True,
                )
            return

        if args.multi_joint:
            valid = []
            skipped = []
            amplitude_fraction = (
                args.amplitude_fraction
                if args.amplitude_fraction is not None
                else DEFAULT_AMPLITUDE_FRACTION
            )
            for selected_order, dof_index in enumerate(selected_indices):
                dof_name = dof_names[dof_index]
                profile = _limit_sine_profile(
                    lower[dof_index], upper[dof_index], amplitude_fraction=amplitude_fraction
                )
                if profile is None:
                    skipped.append(dof_name)
                    print(
                        f"[sinusoidal] joint={dof_name} skipped non-finite "
                        f"limits limits=({float(lower[dof_index]):.6f}, "
                        f"{float(upper[dof_index]):.6f})",
                        flush=True,
                    )
                    continue

                default_value = float(default_target[0, dof_index].item())
                center = _sine_center(default_value, profile, args.sine_center)
                nearest_limit = min(
                    max(0.0, center - profile["lower"]),
                    max(0.0, profile["upper"] - center),
                )
                valid.append(
                    {
                        "dof_index": int(dof_index),
                        "dof_name": dof_name,
                        "order": int(selected_order),
                        "profile": profile,
                        "center": center,
                        "default_value": default_value,
                        "nearest_limit": nearest_limit,
                        "amplitude": nearest_limit * amplitude_fraction,
                    }
                )

            if not valid:
                raise RuntimeError("No selected joints had usable finite limits for --multi_joint")

            valid_indices = torch.tensor(
                [item["dof_index"] for item in valid],
                device=args.device,
                dtype=torch.long,
            )
            num_active = int(valid_indices.numel())
            centers = torch.tensor(
                [item["center"] for item in valid],
                device=args.device,
                dtype=torch.float32,
            )
            amplitudes = torch.tensor(
                [item["amplitude"] for item in valid],
                device=args.device,
                dtype=torch.float32,
            )
            lowers = torch.tensor(
                [item["profile"]["lower"] for item in valid],
                device=args.device,
                dtype=torch.float32,
            )
            uppers = torch.tensor(
                [item["profile"]["upper"] for item in valid],
                device=args.device,
                dtype=torch.float32,
            )
            if args.multi_joint_phase == "in_phase":
                phases = torch.zeros(num_active, device=args.device)
            elif args.multi_joint_phase == "alternating":
                phases = (
                    torch.arange(num_active, device=args.device, dtype=torch.float32) % 2.0
                ) * math.pi
            else:
                phases = torch.arange(num_active, device=args.device, dtype=torch.float32) * (
                    2.0 * math.pi / max(num_active, 1)
                )

            ramp_start = _data_tensor(robot.data.joint_pos, args.device).clone()
            reset_target = default_target.clone()
            reset_target[:, valid_indices] = centers.unsqueeze(0).expand(args.num_envs, -1)
            robot.actuators.target_command.set_velocity_index(value=zeros, env_ids=env_indices)
            for warmup_index in range(warmup_steps):
                alpha = float(warmup_index + 1) / float(warmup_steps)
                ramp_target = ramp_start + (reset_target - ramp_start) * alpha
                robot.actuators.target_command.set_position_index(
                    value=ramp_target, env_ids=env_indices
                )
                robot.actuators.target_command.set_velocity_index(value=zeros, env_ids=env_indices)
                _apply_gravity_ff()
                _step_sim(sim, robot, render=use_viz, dt=args.physics_dt)
                measured_steps += 1
            robot.actuators.target_command.set_position_index(
                value=reset_target, env_ids=env_indices
            )
            robot.actuators.target_command.set_velocity_index(value=zeros, env_ids=env_indices)

            active_sq_sum = torch.zeros(num_active, device=args.device)
            active_count = torch.zeros(num_active, device=args.device)
            active_max = torch.zeros(num_active, device=args.device)
            active_vel_sq_sum = torch.zeros(num_active, device=args.device)
            active_vel_count = torch.zeros(num_active, device=args.device)
            active_vel_max = torch.zeros(num_active, device=args.device)
            command_max = torch.zeros(num_active, device=args.device)
            actual_min = torch.full((num_active,), float("inf"), device=args.device)
            actual_max = torch.full((num_active,), float("-inf"), device=args.device)
            target_min = torch.full((num_active,), float("inf"), device=args.device)
            target_max = torch.full((num_active,), float("-inf"), device=args.device)
            command_min = torch.full((num_active,), float("inf"), device=args.device)
            command_max_value = torch.full((num_active,), float("-inf"), device=args.device)
            passive_max = 0.0
            passive_worst = None
            passive_watch_max = 0.0
            passive_watch_worst = None
            commanded_sq_sum = 0.0
            commanded_count = 0
            commanded_max = 0.0
            commanded_worst = None
            target = reset_target.clone()
            velocity_target = zeros.clone()

            valid_set = set(int(idx) for idx in valid_indices.tolist())
            passive_indices = torch.tensor(
                [idx for idx in range(len(dof_names)) if idx not in valid_set],
                device=args.device,
                dtype=torch.long,
            )
            passive_watch_indices = torch.empty(0, device=args.device, dtype=torch.long)
            if args.passive_watch_regex:
                passive_watch_pattern = re.compile(args.passive_watch_regex)
                passive_watch_indices = torch.tensor(
                    [
                        int(idx)
                        for idx in passive_indices.tolist()
                        if passive_watch_pattern.search(dof_names[int(idx)])
                    ],
                    device=args.device,
                    dtype=torch.long,
                )

            for step_index in range(measure_steps + 1):
                t = float(step_index) * float(args.duration_per_joint) / float(measure_steps)
                raw = centers + amplitudes * torch.sin(omega * t + phases)
                limited = torch.minimum(torch.maximum(raw, lowers), uppers)
                is_limited = limited != raw

                target.copy_(reset_target)
                target[:, valid_indices] = limited.unsqueeze(0).expand(args.num_envs, -1)
                velocity_target.zero_()
                if args.velocity_targets:
                    joint_vel = amplitudes * omega * torch.cos(omega * t + phases)
                    joint_vel = torch.where(is_limited, torch.zeros_like(joint_vel), joint_vel)
                    velocity_target[:, valid_indices] = joint_vel.unsqueeze(0).expand(
                        args.num_envs, -1
                    )

                robot.actuators.target_command.set_position_index(value=target, env_ids=env_indices)
                robot.actuators.target_command.set_velocity_index(
                    value=velocity_target, env_ids=env_indices
                )
                _apply_gravity_ff()
                _step_sim(sim, robot, render=use_viz, dt=args.physics_dt)
                measured_steps += 1

                q = _data_tensor(robot.data.joint_pos, args.device)
                qd = _data_tensor(robot.data.joint_vel, args.device)
                active_q = q[:, valid_indices]
                active_qd = qd[:, valid_indices]
                active_target = limited.unsqueeze(0).expand_as(active_q)
                active_vel_target = velocity_target[:, valid_indices]
                active_command = raw.unsqueeze(0).expand_as(active_q)
                active_err = (active_q - active_target).abs()
                active_vel_err = (active_qd - active_vel_target).abs()
                active_sq_sum += (active_err * active_err).sum(dim=0)
                active_count += active_err.shape[0]
                active_max = torch.maximum(active_max, active_err.max(dim=0).values)
                active_vel_sq_sum += (active_vel_err * active_vel_err).sum(dim=0)
                active_vel_count += active_vel_err.shape[0]
                active_vel_max = torch.maximum(active_vel_max, active_vel_err.max(dim=0).values)
                command_max = torch.maximum(
                    command_max, (active_q - active_command).abs().max(dim=0).values
                )
                actual_min = torch.minimum(actual_min, active_q.min(dim=0).values)
                actual_max = torch.maximum(actual_max, active_q.max(dim=0).values)
                target_min = torch.minimum(target_min, limited)
                target_max = torch.maximum(target_max, limited)
                command_min = torch.minimum(command_min, raw)
                command_max_value = torch.maximum(command_max_value, raw)
                commanded_err = (q - target).abs()
                commanded_sq_sum += float((commanded_err * commanded_err).sum().item())
                commanded_count += int(commanded_err.numel())
                step_commanded_max, step_commanded_arg = commanded_err.reshape(-1).max(dim=0)
                step_commanded_max_f = float(step_commanded_max.item())
                if step_commanded_max_f > commanded_max:
                    commanded_max = step_commanded_max_f
                    commanded_worst_slot = int(step_commanded_arg.item()) % max(len(dof_names), 1)
                    commanded_worst = dof_names[commanded_worst_slot]

                if passive_indices.numel() > 0:
                    passive_err = (q[:, passive_indices] - default_target[:, passive_indices]).abs()
                    step_passive_max, step_passive_arg = passive_err.reshape(-1).max(dim=0)
                    step_passive_max_f = float(step_passive_max.item())
                    if step_passive_max_f > passive_max:
                        passive_max = step_passive_max_f
                        passive_slot = int(step_passive_arg.item()) % int(passive_indices.numel())
                        passive_worst = dof_names[int(passive_indices[passive_slot].item())]
                if passive_watch_indices.numel() > 0:
                    passive_watch_err = (
                        q[:, passive_watch_indices] - default_target[:, passive_watch_indices]
                    ).abs()
                    step_watch_max, step_watch_arg = passive_watch_err.reshape(-1).max(dim=0)
                    step_watch_max_f = float(step_watch_max.item())
                    if step_watch_max_f > passive_watch_max:
                        passive_watch_max = step_watch_max_f
                        watch_slot = int(step_watch_arg.item()) % int(passive_watch_indices.numel())
                        passive_watch_worst = dof_names[
                            int(passive_watch_indices[watch_slot].item())
                        ]

            robot.actuators.target_command.set_position_index(
                value=default_target, env_ids=env_indices
            )
            robot.actuators.target_command.set_velocity_index(value=zeros, env_ids=env_indices)

            active_rms = torch.sqrt(active_sq_sum / torch.clamp(active_count, min=1.0))
            active_vel_rms = torch.sqrt(active_vel_sq_sum / torch.clamp(active_vel_count, min=1.0))
            commanded_rms = math.sqrt(commanded_sq_sum / max(commanded_count, 1))
            overshoot_upper = torch.clamp(actual_max - target_max, min=0.0)
            overshoot_lower = torch.clamp(target_min - actual_min, min=0.0)
            overshoot = torch.maximum(overshoot_upper, overshoot_lower)

            worst_max, worst_arg = active_max.max(dim=0)
            worst_rms, worst_rms_arg = active_rms.max(dim=0)
            worst_overshoot, worst_overshoot_arg = overshoot.max(dim=0)
            worst_vel_rms, worst_vel_rms_arg = active_vel_rms.max(dim=0)
            worst_vel_max, worst_vel_max_arg = active_vel_max.max(dim=0)
            print(
                "[sinusoidal] multi_joint "
                f"joints={num_active} skipped={len(skipped)} "
                f"phase={args.multi_joint_phase} freq={frequency:.3f}Hz "
                f"rms_mean={active_rms.mean().item():.6f} "
                f"rms_worst={worst_rms.item():.6f} "
                f"rms_worst_joint={valid[int(worst_rms_arg.item())]['dof_name']} "
                f"max_worst={worst_max.item():.6f} "
                f"max_worst_joint={valid[int(worst_arg.item())]['dof_name']} "
                f"overshoot_worst={worst_overshoot.item():.6f} "
                f"overshoot_worst_joint={valid[int(worst_overshoot_arg.item())]['dof_name']} "
                f"vel_rms_worst={worst_vel_rms.item():.6f} "
                f"vel_rms_worst_joint={valid[int(worst_vel_rms_arg.item())]['dof_name']} "
                f"vel_max_worst={worst_vel_max.item():.6f} "
                f"vel_max_worst_joint={valid[int(worst_vel_max_arg.item())]['dof_name']} "
                f"commanded_rms={commanded_rms:.6f} "
                f"commanded_max={commanded_max:.6f} "
                f"commanded_worst={commanded_worst} "
                f"passive_max={passive_max:.6f} "
                f"passive_worst={passive_worst} "
                f"passive_watch_max={passive_watch_max:.6f} "
                f"passive_watch_worst={passive_watch_worst}",
                flush=True,
            )

            for local_i, item in enumerate(valid):
                actual_min_f = float(actual_min[local_i].item())
                actual_max_f = float(actual_max[local_i].item())
                target_min_f = float(target_min[local_i].item())
                target_max_f = float(target_max[local_i].item())
                command_min_f = float(command_min[local_i].item())
                command_max_f = float(command_max_value[local_i].item())
                result = {
                    "joint": item["dof_name"],
                    "dof_index": int(item["dof_index"]),
                    "order": int(item["order"]),
                    "mode": "multi_joint",
                    "limit_lower": float(item["profile"]["lower"]),
                    "limit_upper": float(item["profile"]["upper"]),
                    "center": float(item["center"]),
                    "half_range": float(item["profile"]["half_range"]),
                    "command_amplitude": float(item["amplitude"]),
                    "default_value": float(item["default_value"]),
                    "nearest_limit_from_default": float(item["nearest_limit"]),
                    "start_value": float(item["default_value"]),
                    "phase": float(phases[local_i].item()),
                    "amplitude_fraction": float(amplitude_fraction),
                    "cycles": float(cycles),
                    "frequency": float(frequency),
                    "rms": float(active_rms[local_i].item()),
                    "max": float(active_max[local_i].item()),
                    "vel_rms": float(active_vel_rms[local_i].item()),
                    "vel_max": float(active_vel_max[local_i].item()),
                    "command_max": float(command_max[local_i].item()),
                    "overshoot": float(overshoot[local_i].item()),
                    "commanded_rms": float(commanded_rms),
                    "commanded_max": float(commanded_max),
                    "commanded_worst": commanded_worst,
                    "passive_max": float(passive_max),
                    "passive_worst": passive_worst,
                    "passive_watch_max": float(passive_watch_max),
                    "passive_watch_worst": passive_watch_worst,
                    "actual_span": float(actual_max_f - actual_min_f),
                    "target_span": float(target_max_f - target_min_f),
                    "command_span": float(command_max_f - command_min_f),
                    "actual_min": actual_min_f,
                    "actual_max": actual_max_f,
                    "target_min": target_min_f,
                    "target_max": target_max_f,
                    "command_min": command_min_f,
                    "command_max_value": command_max_f,
                }
                results.append(result)

                joint_failures = []
                finite_metrics = (
                    math.isfinite(result["rms"])
                    and math.isfinite(result["max"])
                    and math.isfinite(result["passive_max"])
                    and math.isfinite(result["actual_min"])
                    and math.isfinite(result["actual_max"])
                )
                if not finite_metrics:
                    joint_failures.append(
                        "non-finite tracking metric "
                        f"rms={result['rms']} max={result['max']} "
                        f"passive_max={result['passive_max']} "
                        f"actual_min={result['actual_min']} "
                        f"actual_max={result['actual_max']}"
                    )
                if (
                    args.max_joint_tracking_rms is not None
                    and result["rms"] > args.max_joint_tracking_rms
                ):
                    joint_failures.append(
                        f"rms {result['rms']:.6f} > {args.max_joint_tracking_rms:.6f}"
                    )
                if (
                    args.max_joint_tracking_max is not None
                    and result["max"] > args.max_joint_tracking_max
                ):
                    joint_failures.append(
                        f"max {result['max']:.6f} > {args.max_joint_tracking_max:.6f}"
                    )
                if (
                    args.max_commanded_joint_max is not None
                    and commanded_max > args.max_commanded_joint_max
                ):
                    joint_failures.append(
                        f"commanded_max {commanded_max:.6f} > {args.max_commanded_joint_max:.6f}"
                    )
                if (
                    args.max_passive_joint_max is not None
                    and passive_max > args.max_passive_joint_max
                ):
                    joint_failures.append(
                        f"passive_max {passive_max:.6f} > {args.max_passive_joint_max:.6f}"
                    )
                if joint_failures:
                    failures.append(f"{item['dof_name']}: " + "; ".join(joint_failures))

            selected_indices = []

        for selected_order, dof_index in enumerate(selected_indices):
            dof_name = dof_names[dof_index]
            profile = _limit_sine_profile(
                lower[dof_index],
                upper[dof_index],
                amplitude_fraction=(
                    args.amplitude_fraction
                    if args.amplitude_fraction is not None
                    else DEFAULT_AMPLITUDE_FRACTION
                ),
            )
            if profile is None:
                print(
                    f"[sinusoidal] joint={dof_name} skipped non-finite limits "
                    f"limits=({float(lower[dof_index]):.6f}, "
                    f"{float(upper[dof_index]):.6f})",
                    flush=True,
                )
                continue

            default_value = float(default_target[0, dof_index].item())
            amplitude_fraction = (
                args.amplitude_fraction
                if args.amplitude_fraction is not None
                else DEFAULT_AMPLITUDE_FRACTION
            )
            center, amplitude, phase, start_value = _single_joint_sine_parameters(
                default_value, profile, args.sine_center, amplitude_fraction
            )
            ramp_start = _data_tensor(robot.data.joint_pos, args.device).clone()
            reset_target = default_target.clone()
            reset_target[:, dof_index] = start_value

            # A reduced midpoint sweep may not include the default pose. Warm
            # up to its actual first target to avoid a step at measurement start.
            robot.actuators.target_command.set_velocity_index(value=zeros, env_ids=env_indices)
            for warmup_index in range(warmup_steps):
                alpha = float(warmup_index + 1) / float(warmup_steps)
                ramp_target = ramp_start + (reset_target - ramp_start) * alpha
                robot.actuators.target_command.set_position_index(
                    value=ramp_target, env_ids=env_indices
                )
                robot.actuators.target_command.set_velocity_index(value=zeros, env_ids=env_indices)
                _apply_gravity_ff()
                _step_sim(sim, robot, render=use_viz, dt=args.physics_dt)
                measured_steps += 1
            robot.actuators.target_command.set_position_index(
                value=reset_target, env_ids=env_indices
            )
            robot.actuators.target_command.set_velocity_index(value=zeros, env_ids=env_indices)

            active_sq_sum = 0.0
            active_count = 0
            active_max = 0.0
            active_vel_sq_sum = 0.0
            active_vel_count = 0
            active_vel_max = 0.0
            command_max = 0.0
            passive_max = 0.0
            passive_worst = None
            passive_watch_max = 0.0
            passive_watch_worst = None
            commanded_sq_sum = 0.0
            commanded_count = 0
            commanded_max_metric = 0.0
            commanded_worst = None
            actual_min = float("inf")
            actual_max = float("-inf")
            target_min = float("inf")
            target_max = float("-inf")
            command_min = float("inf")
            command_max_value = float("-inf")
            target = reset_target.clone()
            velocity_target = zeros.clone()
            passive_indices = all_joint_indices[all_joint_indices != dof_index]
            passive_watch_indices = torch.empty(0, device=args.device, dtype=torch.long)
            if args.passive_watch_regex:
                passive_watch_pattern = re.compile(args.passive_watch_regex)
                passive_watch_indices = torch.tensor(
                    [
                        int(idx)
                        for idx in passive_indices.tolist()
                        if passive_watch_pattern.search(dof_names[int(idx)])
                    ],
                    device=args.device,
                    dtype=torch.long,
                )

            for step_index in range(measure_steps + 1):
                t = float(step_index) * float(args.duration_per_joint) / float(measure_steps)
                raw_target = center + amplitude * math.sin(omega * t + phase)
                limited_target = min(profile["upper"], max(profile["lower"], raw_target))
                is_limited = limited_target != raw_target

                target.copy_(reset_target)
                target[:, dof_index] = limited_target
                velocity_target.zero_()
                if args.velocity_targets and not is_limited:
                    velocity_target[:, dof_index] = amplitude * omega * math.cos(omega * t + phase)

                robot.actuators.target_command.set_position_index(value=target, env_ids=env_indices)
                robot.actuators.target_command.set_velocity_index(
                    value=velocity_target, env_ids=env_indices
                )
                _apply_gravity_ff()
                _step_sim(sim, robot, render=use_viz, dt=args.physics_dt)
                measured_steps += 1

                q = _data_tensor(robot.data.joint_pos, args.device)
                qd = _data_tensor(robot.data.joint_vel, args.device)
                target_value = float(limited_target)
                target_velocity = (
                    float(velocity_target[0, dof_index].item())
                    if args.velocity_targets and not is_limited
                    else 0.0
                )
                active_err = (q[:, dof_index] - target_value).abs()
                active_vel_err = (qd[:, dof_index] - target_velocity).abs()
                actual_min = min(actual_min, float(q[:, dof_index].min().item()))
                actual_max = max(actual_max, float(q[:, dof_index].max().item()))
                target_min = min(target_min, target_value)
                target_max = max(target_max, target_value)
                command_min = min(command_min, raw_target)
                command_max_value = max(command_max_value, raw_target)
                active_sq_sum += float((active_err * active_err).sum().item())
                active_count += int(active_err.numel())
                active_max = max(active_max, float(active_err.max().item()))
                active_vel_sq_sum += float((active_vel_err * active_vel_err).sum().item())
                active_vel_count += int(active_vel_err.numel())
                active_vel_max = max(active_vel_max, float(active_vel_err.max().item()))
                command_max = max(
                    command_max,
                    float((q[:, dof_index] - raw_target).abs().max().item()),
                )
                commanded_err = (q - target).abs()
                commanded_sq_sum += float((commanded_err * commanded_err).sum().item())
                commanded_count += int(commanded_err.numel())
                step_commanded_max, step_commanded_arg = commanded_err.reshape(-1).max(dim=0)
                step_commanded_max_f = float(step_commanded_max.item())
                if step_commanded_max_f > commanded_max_metric:
                    commanded_max_metric = step_commanded_max_f
                    commanded_worst_slot = int(step_commanded_arg.item()) % max(len(dof_names), 1)
                    commanded_worst = dof_names[commanded_worst_slot]
                if passive_indices.numel() > 0:
                    passive_err = (q[:, passive_indices] - default_target[:, passive_indices]).abs()
                    step_passive_max, step_passive_arg = passive_err.reshape(-1).max(dim=0)
                    step_passive_max_f = float(step_passive_max.item())
                    if step_passive_max_f > passive_max:
                        passive_max = step_passive_max_f
                        passive_slot = int(step_passive_arg.item()) % int(passive_indices.numel())
                        passive_worst = dof_names[int(passive_indices[passive_slot].item())]
                if passive_watch_indices.numel() > 0:
                    passive_watch_err = (
                        q[:, passive_watch_indices] - default_target[:, passive_watch_indices]
                    ).abs()
                    step_watch_max, step_watch_arg = passive_watch_err.reshape(-1).max(dim=0)
                    step_watch_max_f = float(step_watch_max.item())
                    if step_watch_max_f > passive_watch_max:
                        passive_watch_max = step_watch_max_f
                        watch_slot = int(step_watch_arg.item()) % int(passive_watch_indices.numel())
                        passive_watch_worst = dof_names[
                            int(passive_watch_indices[watch_slot].item())
                        ]

            # Drive smoothly back to the default pose over the warmup window,
            # then reset joint state. Heavy joints swept through their full
            # travel lag the commanded sine badly and do not land on the default
            # on their own; this returns each sweep to the initial pose so the
            # next joint is an independent diagnostic.
            settle_start = _data_tensor(robot.data.joint_pos, args.device).clone()
            for settle_index in range(warmup_steps):
                alpha = float(settle_index + 1) / float(warmup_steps)
                settle_target = settle_start + (default_target - settle_start) * alpha
                robot.actuators.target_command.set_position_index(
                    value=settle_target, env_ids=env_indices
                )
                robot.actuators.target_command.set_velocity_index(value=zeros, env_ids=env_indices)
                _apply_gravity_ff()
                _step_sim(sim, robot, render=use_viz, dt=args.physics_dt)
                measured_steps += 1
            robot.write_joint_state_to_sim_index(
                position=default_target, velocity=zeros, env_ids=env_indices
            )
            robot.actuators.target_command.set_position_index(
                value=default_target, env_ids=env_indices
            )
            robot.actuators.target_command.set_velocity_index(value=zeros, env_ids=env_indices)

            active_rms = math.sqrt(active_sq_sum / max(active_count, 1))
            active_vel_rms = math.sqrt(active_vel_sq_sum / max(active_vel_count, 1))
            commanded_rms = math.sqrt(commanded_sq_sum / max(commanded_count, 1))
            overshoot = max(
                0.0,
                actual_max - target_max,
                target_min - actual_min,
            )
            result = {
                "joint": dof_name,
                "dof_index": int(dof_index),
                "order": int(selected_order),
                "mode": "single_joint",
                "limit_lower": float(profile["lower"]),
                "limit_upper": float(profile["upper"]),
                "center": float(center),
                "half_range": float(profile["half_range"]),
                "command_amplitude": float(amplitude),
                "default_value": float(default_value),
                "start_value": float(start_value),
                "phase": float(phase),
                "amplitude_fraction": float(amplitude_fraction),
                "cycles": float(cycles),
                "frequency": float(frequency),
                "rms": float(active_rms),
                "max": float(active_max),
                "vel_rms": float(active_vel_rms),
                "vel_max": float(active_vel_max),
                "command_max": float(command_max),
                "overshoot": float(overshoot),
                "commanded_rms": float(commanded_rms),
                "commanded_max": float(commanded_max_metric),
                "commanded_worst": commanded_worst,
                "passive_max": float(passive_max),
                "passive_worst": passive_worst,
                "passive_watch_max": float(passive_watch_max),
                "passive_watch_worst": passive_watch_worst,
                "actual_span": float(actual_max - actual_min),
                "target_span": float(target_max - target_min),
                "command_span": float(command_max_value - command_min),
                "actual_min": float(actual_min),
                "actual_max": float(actual_max),
                "target_min": float(target_min),
                "target_max": float(target_max),
                "command_min": float(command_min),
                "command_max_value": float(command_max_value),
            }
            results.append(result)
            print(
                "[sinusoidal] "
                f"joint={dof_name} limits=({profile['lower']:.6f},"
                f"{profile['upper']:.6f}) "
                f"cmd_amp={amplitude:.6f} freq={frequency:.3f}Hz "
                f"rms={active_rms:.6f} max={active_max:.6f} "
                f"vel_rms={active_vel_rms:.6f} "
                f"vel_max={active_vel_max:.6f} "
                f"command_max={command_max:.6f} "
                f"overshoot={overshoot:.6f} "
                f"commanded_rms={commanded_rms:.6f} "
                f"commanded_max={commanded_max_metric:.6f} "
                f"commanded_worst={commanded_worst} "
                f"passive_max={passive_max:.6f} "
                f"passive_worst={passive_worst} "
                f"passive_watch_max={passive_watch_max:.6f} "
                f"passive_watch_worst={passive_watch_worst} "
                f"actual_span={(actual_max - actual_min):.6f} "
                f"target_span={(target_max - target_min):.6f} "
                f"command_span={(command_max_value - command_min):.6f}",
                flush=True,
            )

            joint_failures = []
            finite_metrics = (
                math.isfinite(active_rms)
                and math.isfinite(active_max)
                and math.isfinite(commanded_max_metric)
                and math.isfinite(passive_max)
                and math.isfinite(actual_min)
                and math.isfinite(actual_max)
            )
            if not finite_metrics:
                joint_failures.append(
                    "non-finite tracking metric "
                    f"rms={active_rms} max={active_max} "
                    f"commanded_max={commanded_max_metric} "
                    f"passive_max={passive_max} actual_min={actual_min} "
                    f"actual_max={actual_max}"
                )
            if args.max_joint_tracking_rms is not None and active_rms > args.max_joint_tracking_rms:
                joint_failures.append(f"rms {active_rms:.6f} > {args.max_joint_tracking_rms:.6f}")
            if args.max_joint_tracking_max is not None and active_max > args.max_joint_tracking_max:
                joint_failures.append(f"max {active_max:.6f} > {args.max_joint_tracking_max:.6f}")
            if (
                args.max_commanded_joint_max is not None
                and commanded_max_metric > args.max_commanded_joint_max
            ):
                joint_failures.append(
                    f"commanded_max {commanded_max_metric:.6f} > {args.max_commanded_joint_max:.6f}"
                )
            if args.max_passive_joint_max is not None and passive_max > args.max_passive_joint_max:
                joint_failures.append(
                    f"passive_max {passive_max:.6f} > {args.max_passive_joint_max:.6f}"
                )
            if joint_failures:
                failures.append(f"{dof_name}: " + "; ".join(joint_failures))

        final_q = _data_tensor(robot.data.joint_pos, args.device)
        final_err = (final_q - default_target).abs()
        final_default_error_max_tensor, final_default_error_arg = final_err.reshape(-1).max(dim=0)
        final_default_error_max = float(final_default_error_max_tensor.item())
        final_default_worst_slot = int(final_default_error_arg.item()) % max(len(dof_names), 1)
        final_default_worst = dof_names[final_default_worst_slot] if dof_names else None

        summary = {
            "robot": args.robot,
            "usd_path": str(usd_path),
            "physics_dt": float(args.physics_dt),
            "warmup_time": float(args.warmup_time),
            "ground_plane": bool(add_ground_plane),
            "spawn_height": float(spawn_height),
            "duration_per_joint": float(args.duration_per_joint),
            "cycles": float(cycles),
            "amplitude_fraction": float(
                args.amplitude_fraction
                if args.amplitude_fraction is not None
                else DEFAULT_AMPLITUDE_FRACTION
            ),
            "frequency": float(frequency),
            "velocity_targets": bool(args.velocity_targets),
            "multi_joint": bool(args.multi_joint),
            "multi_joint_phase": str(args.multi_joint_phase),
            "joint_regex": selection_joint_regex,
            "base_mode": str(args.base_mode),
            "articulation_root_path": str(articulation_root_path),
            "view_prim_paths_expr": str(view_prim_paths_expr),
            "effort_scale": float(args.effort_scale),
            "num_tested_joints": len(results),
            "num_envs": int(args.num_envs),
            "env_spacing": float(args.env_spacing),
            "env_origins": env_info.env_origins.detach().cpu().tolist(),
            "final_default_error_max": final_default_error_max,
            "final_default_worst": final_default_worst,
            "results": results,
            "failures": failures,
        }
        if args.result_path is not None:
            args.result_path.parent.mkdir(parents=True, exist_ok=True)
            args.result_path.write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        if failures:
            raise SystemExit("Sinusoidal PD tracking assertion failed: " + " | ".join(failures))
        if not results:
            raise SystemExit("No joints were tested; selected joints had no usable finite limits")

        worst = max(results, key=lambda item: item["max"])
        status = (
            "PASS"
            if (
                args.max_joint_tracking_rms is not None
                or args.max_joint_tracking_max is not None
                or args.max_passive_joint_max is not None
            )
            else "DONE"
        )
        print(
            f"[sinusoidal] {status} robot={args.robot} joints={len(results)} "
            f"worst={worst['joint']} rms={worst['rms']:.6f} "
            f"max={worst['max']:.6f} "
            f"final_default_error_max={final_default_error_max:.6f} "
            f"final_default_worst={final_default_worst} usd={usd_path}",
            flush=True,
        )
        if args.measure_fps:
            elapsed = max(time.perf_counter() - fps_start, 1.0e-9)
            env_steps = measured_steps * args.num_envs
            print(
                f"[fps] sinusoidal fps={env_steps / elapsed:.2f} "
                f"env_steps={env_steps} control_steps={measured_steps} "
                f"num_envs={args.num_envs} "
                f"wallclock={elapsed:.3f}s "
                f"control_fps={measured_steps / elapsed:.2f}",
                flush=True,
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
