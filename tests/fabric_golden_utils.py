import json
import math
import numbers
import os
from pathlib import Path

import torch

ROBOT_NAMES = ("franka", "kuka_allegro", "droid", "droid_fr3", "rizon4s_sharpa")
GOLDEN_SCHEMA_VERSION = 1
# Max residual palm-position error after stepping to an offset target. Observed
# residuals are sub-mm; a broken/non-reaching fabric is
# cm-level, so 5mm cleanly separates "converged" from a regression.
CONVERGENCE_TOL_M = 5.0e-3
DEFAULT_DEVICE = os.environ.get("FABRICS_SIM_TEST_DEVICE", "cuda:0")
DEFAULT_TIMESTEP = 1.0 / 60.0
# Random-state sweep: M and f compared across a large fixed-seed batch of
# uniformly sampled states, complementing the single deterministic probe.
# Batch is per robot because the repulsion pullback can materialize a
# (batch, n_spheres, nj, nj) fp32 intermediate during generation (a robot with
# many spheres and joints can need several GiB at the default size). A robot
# missing here fails loudly: pick a size consciously when adding one.
# metric_inv is deliberately not part of the sweep: inversion error grows
# with the metric's condition number at near-limit states, and the inverse
# kernels are covered by tests/ldu_inverse_test.py.
RANDOM_SWEEP_SEED = 1234
RANDOM_SWEEP_BATCH = {
    "droid": 8192,
    "droid_fr3": 8192,
    "franka": 8192,
    "kuka_allegro": 8192,
    "rizon4s_sharpa": 8192,
}


def golden_path():
    return Path(__file__).resolve().parent / "goldens" / "fabric_behavior_goldens.json"


def initialize_runtime(device=DEFAULT_DEVICE):
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {device}")

    from fabrics_sim.utils.utils import initialize_warp

    torch.manual_seed(7)
    if device.startswith("cuda"):
        torch.cuda.manual_seed(7)
    initialize_warp(device.split(":", 1)[1] if device.startswith("cuda:") else "0")


def _round_float(value, digits=8):
    value = float(value)
    if not math.isfinite(value):
        return value
    return round(value, digits)


def _flatten_numeric(value):
    if hasattr(value, "detach"):
        value = value.detach()
    if isinstance(value, torch.Tensor):
        return value.float().cpu().reshape(-1)
    return torch.as_tensor(value, dtype=torch.float32).reshape(-1)


def tensor_signature(value, *, sample_count=12):
    flat = _flatten_numeric(value)
    if flat.numel() == 0:
        return {
            "shape": list(value.shape) if hasattr(value, "shape") else [0],
            "stats": {},
            "head": [],
            "tail": [],
        }

    return {
        "shape": list(value.shape) if hasattr(value, "shape") else [int(flat.numel())],
        "stats": {
            "min": _round_float(flat.min().item()),
            "max": _round_float(flat.max().item()),
            "mean": _round_float(flat.mean().item()),
            "sum": _round_float(flat.sum().item()),
            "l2": _round_float(torch.linalg.vector_norm(flat).item()),
        },
        "head": (
            [_round_float(v) for v in flat[:sample_count].tolist()]
            if sample_count > 0
            else []
        ),
        "tail": (
            [_round_float(v) for v in flat[-sample_count:].tolist()]
            if sample_count > 0
            else []
        ),
    }


def _float_list(value):
    flat = _flatten_numeric(value)
    return [_round_float(v) for v in flat.tolist()]


def _selected_indices(count):
    if count <= 0:
        return []
    indices = {0, count - 1, count // 2}
    if count > 3:
        indices.add(count // 3)
        indices.add((2 * count) // 3)
    return sorted(indices)


def _selected_names(names):
    names = sorted(names)
    return [names[i] for i in _selected_indices(len(names))]


def _joint_child_links_by_name(info, link_names):
    return {
        joint_name: link_names[int(link_index)]
        for joint_name, link_index in zip(info.cspace_names, info.cspace2link)
    }


def _joint_limits_by_name(info):
    return {
        joint_name: [_round_float(limits[0]), _round_float(limits[1])]
        for joint_name, limits in zip(info.cspace_names, info.cspace_joint_limits)
    }


def _make_targets(fabric, q):
    targets = {}
    for body_part in fabric.body_parts:
        targets[body_part["name"] + "_cspace"] = q[:, body_part["joint_indices"]].clone()
    for arm_part in fabric.arm_parts:
        targets[arm_part["name"] + "_pose"] = (
            fabric.get_palm_pose(q, "euler_zyx", arm_name=arm_part["name"])
            .detach()
            .clone()
        )
    targets["torque"] = torch.zeros_like(q)
    return targets


def _compute_convergence(fabric, object_ids, object_indicator, object_transforms,
                         object_velocities, *, device, timestep, steps=300):
    """Drive the first arm's palm to an offset target and step the fabric, recording
    the reaching trajectory. This is the behavior contract the goldens honor:
    the palm-pose error must fall from the initial offset toward ~0 (convergence),
    and the final joint configuration is a stable fingerprint of that behavior.
    Deterministic: fixed default_config start, zero velocity, fixed target offset."""
    from fabrics_sim.integrator.integrators import DisplacementIntegrator

    integrator = DisplacementIntegrator(fabric)
    q = fabric.default_config.clone().contiguous()
    qd = torch.zeros(1, fabric.num_joints, device=device)
    qdd = torch.zeros(1, fabric.num_joints, device=device)

    fabric.set_action_mode("arm_pose_other_cspace_pos")
    targets = _make_targets(fabric, q)
    arm = fabric.arm_parts[0]["name"]
    target_pose = targets[arm + "_pose"].clone()
    target_pose[:, 0] += 0.05          # +5 cm in x and z: a small, reachable move
    target_pose[:, 2] += 0.05
    targets[arm + "_pose"] = target_pose
    sphere_weights = fabric.create_sphere_repulsion_weights()

    checkpoints = (0, 25, 50, 100, 200, steps - 1)
    error_by_step = {}
    for i in range(steps):
        fabric.set_features(
            targets,
            batched_cspace_position=q.detach(),
            batched_cspace_velocity=qd.detach(),
            object_ids=object_ids,
            object_indicator=object_indicator,
            object_transforms=object_transforms,
            object_velocities=object_velocities,
            sphere_repulsion_weights=sphere_weights,
        )
        q, qd, qdd = integrator.step(q.detach(), qd.detach(), qdd.detach(), timestep)
        if i in checkpoints:
            palm = fabric.get_palm_pose(q, "euler_zyx", arm_name=arm)
            error_by_step[str(i)] = _round_float(
                (palm[:, :3] - target_pose[:, :3]).norm().item())

    return {
        "arm": arm,
        "steps": steps,
        "initial_palm_pos_error": error_by_step[str(0)],
        "final_palm_pos_error": error_by_step[str(steps - 1)],
    }


def _canonical_euler(pose):
    """Wrap the euler angles of a pose into [-pi, pi) so the golden is unique.

    A joint configuration that lands an angle exactly on the +/-pi boundary
    stores whichever sign the arithmetic happened to produce, and the two are
    the same rotation -- franka's palm sits there, so the goldens compared
    +pi against -pi and read a 200% mismatch on identical poses.
    """
    canonical = pose.clone()
    canonical[:, 3:] = (canonical[:, 3:] + math.pi) % (2.0 * math.pi) - math.pi
    return canonical


def _compute_random_sweep(robot_name, *, device, timestep):
    """Signatures of M and f over a fixed-seed batch of random states: q
    uniform within joint limits, qd uniform in [-1, 1] rad/s. Catches numeric
    regressions across the state space that the single deterministic probe
    cannot. Built graph_capturable=True so the sweep exercises the in-place
    accumulation path that CUDA-graph capture records (the probe covers the
    non-capturable path)."""
    from fabrics_sim.fabrics.global_fabric import GlobalFabric
    from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel

    batch_size = RANDOM_SWEEP_BATCH[robot_name]
    fabric = GlobalFabric(
        robot_name + ".yaml",
        batch_size=batch_size,
        device=device,
        timestep=timestep,
        graph_capturable=True,
    )
    world = WorldMeshesModel(
        batch_size=batch_size,
        max_objects_per_env=1,
        device=device,
        world_filename=None,
    )
    object_ids, object_indicator, object_transforms, object_velocities = world.get_object_ids()

    # Drawn on the CPU and moved across: the CUDA RNG does not reproduce the same
    # stream on different GPU architectures, so a device-side draw evaluates the
    # fabric at a different state on different hardware and the goldens compare
    # outputs of different inputs.
    generator = torch.Generator()
    generator.manual_seed(RANDOM_SWEEP_SEED)
    lower = fabric.lower_joint_limits()
    upper = fabric.upper_joint_limits()
    uniform = torch.rand(
        batch_size, fabric.num_joints, generator=generator).to(device)
    q = lower + (upper - lower) * uniform
    qd = (2.0 * torch.rand(
        batch_size, fabric.num_joints, generator=generator) - 1.0).to(device)

    fabric.set_action_mode("cspace_pos")
    fabric.set_features(
        _make_targets(fabric, q),
        batched_cspace_position=q.detach(),
        batched_cspace_velocity=qd.detach(),
        object_ids=object_ids,
        object_indicator=object_indicator,
        object_transforms=object_transforms,
        object_velocities=object_velocities,
        sphere_repulsion_weights=fabric.create_sphere_repulsion_weights(),
    )
    metric, force, _ = fabric.eval_natural(q, qd, timestep)
    return {
        "batch_size": batch_size,
        "seed": RANDOM_SWEEP_SEED,
        "q": tensor_signature(q),
        "qd": tensor_signature(qd),
        "metric": tensor_signature(metric),
        "force": tensor_signature(force),
    }


def compute_robot_golden(robot_name, *, device=DEFAULT_DEVICE, timestep=DEFAULT_TIMESTEP):
    from fabrics_sim.fabrics.global_fabric import GlobalFabric
    from fabrics_sim.utils.warp_compat import ensure_warp_torch
    from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel

    ensure_warp_torch()

    fabric = GlobalFabric(
        robot_name + ".yaml",
        batch_size=1,
        device=device,
        timestep=timestep,
        graph_capturable=False,
    )
    world = WorldMeshesModel(
        batch_size=1,
        max_objects_per_env=1,
        device=device,
        world_filename=None,
    )
    object_ids, object_indicator, object_transforms, object_velocities = world.get_object_ids()

    q = fabric.default_config.clone().contiguous()
    qd = torch.linspace(-0.02, 0.02, fabric.num_joints, device=device).unsqueeze(0)

    # Parser metadata is read from the taskmap-owned kinematics. Do not call
    # raw Kinematics.eval here: taskmaps own public->parser cspace reordering
    # and mimic expansion, so the public behavior check goes through taskmaps.
    body_points_taskmap = fabric.get_taskmap("body_points")
    kinematics = body_points_taskmap.robot_kinematics

    fabric.set_action_mode("cspace_pos")
    fabric.set_features(
        _make_targets(fabric, q),
        batched_cspace_position=q.detach(),
        batched_cspace_velocity=qd.detach(),
        object_ids=object_ids,
        object_indicator=object_indicator,
        object_transforms=object_transforms,
        object_velocities=object_velocities,
        sphere_repulsion_weights=fabric.create_sphere_repulsion_weights(),
    )
    metric, force, metric_inv = fabric.eval_natural(q, qd, timestep)

    body_points = fabric.get_taskmap_position("body_points").detach().reshape(
        1, fabric.num_collision_spheres, 3
    )
    selected_spheres = {
        fabric.collision_sphere_frames[i]: tensor_signature(body_points[:, i, :])
        for i in _selected_indices(fabric.num_collision_spheres)
    }
    palm_poses = {
        arm_part["name"]: tensor_signature(
            _canonical_euler(fabric.get_palm_pose(q, "euler_zyx", arm_name=arm_part["name"]))
        )
        for arm_part in fabric.arm_parts
    }

    info = kinematics.urdf_info
    golden = {
        "robot": robot_name,
        "num_joints": int(fabric.num_joints),
        "joint_names": list(fabric.joint_names),
        "num_links": int(kinematics.num_links),
        "link_names": sorted(kinematics.link_names),
        "num_collision_spheres": int(fabric.num_collision_spheres),
        "collision_sphere_frames": list(fabric.collision_sphere_frames),
        "body_parts": [
            {
                "name": body_part["name"],
                "type": body_part["type"],
                "joint_indices": [int(i) for i in body_part["joint_indices"]],
            }
            for body_part in fabric.body_parts
        ],
        "kinematics": {
            "parsed_joint_names": sorted(info.cspace_names),
            "child_link_by_joint": _joint_child_links_by_name(
                info, kinematics.link_names),
            "joint_limits_by_joint": _joint_limits_by_name(info),
        },
        "values": {
            "default_config": tensor_signature(fabric.default_config),
            "lower_joint_limits": tensor_signature(fabric.lower_joint_limits()),
            "upper_joint_limits": tensor_signature(fabric.upper_joint_limits()),
            "body_points": tensor_signature(body_points),
            "selected_sphere_positions": selected_spheres,
            "palm_poses": palm_poses,
            "metric": tensor_signature(metric),
            "force": tensor_signature(force),
            "metric_inv": tensor_signature(metric_inv),
            "signed_distance": tensor_signature(fabric.base_fabric_repulsion.signed_distance),
            "q_probe": tensor_signature(q),
            "qd_probe": tensor_signature(qd),
        },
        "sphere_radii": _float_list(fabric.collision_sphere_radii),
    }
    golden["random_sweep"] = _compute_random_sweep(
        robot_name, device=device, timestep=timestep)

    # Check convergence as a tolerance-based behavior contract in addition to
    # the stored parser and random-state snapshots.
    conv = _compute_convergence(
        fabric, object_ids, object_indicator, object_transforms,
        object_velocities, device=device, timestep=timestep)
    assert conv["final_palm_pos_error"] < CONVERGENCE_TOL_M, (
        f"{robot_name}: palm did not converge -- final error "
        f"{conv['final_palm_pos_error']:.5f} m (from "
        f"{conv['initial_palm_pos_error']:.5f} m) exceeds {CONVERGENCE_TOL_M} m"
    )
    return golden


def compute_goldens(robot_names=ROBOT_NAMES, *, device=DEFAULT_DEVICE):
    initialize_runtime(device)
    return {
        "schema_version": GOLDEN_SCHEMA_VERSION,
        "robots": {
            robot_name: compute_robot_golden(robot_name, device=device)
            for robot_name in robot_names
        },
    }


def write_goldens(path=None, robot_names=ROBOT_NAMES, *, device=DEFAULT_DEVICE):
    path = golden_path() if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = compute_goldens(robot_names=robot_names, device=device)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_goldens(path=None):
    path = golden_path() if path is None else Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def assert_golden_close(actual, expected, *, path="root", atol=2.0e-4, rtol=5.0e-4):
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected dict, got {type(actual).__name__}"
        assert set(actual) == set(expected), (
            f"{path}: key mismatch. missing={sorted(set(expected) - set(actual))}, "
            f"extra={sorted(set(actual) - set(expected))}"
        )
        for key in expected:
            assert_golden_close(
                actual[key], expected[key], path=f"{path}.{key}", atol=atol, rtol=rtol
            )
        return

    if isinstance(expected, list):
        assert isinstance(actual, list), f"{path}: expected list, got {type(actual).__name__}"
        assert len(actual) == len(expected), (
            f"{path}: length mismatch {len(actual)} != {len(expected)}"
        )
        if all(isinstance(v, numbers.Number) for v in expected + actual):
            has_float = any(isinstance(v, float) for v in expected + actual)
            if has_float:
                expected_t = torch.tensor(expected, dtype=torch.float64)
                actual_t = torch.tensor(actual, dtype=torch.float64)
                assert torch.allclose(actual_t, expected_t, atol=atol, rtol=rtol), (
                    f"{path}: numeric mismatch max_abs="
                    f"{(actual_t - expected_t).abs().max().item():.8e}"
                )
            else:
                assert actual == expected, f"{path}: integer list mismatch"
            return
        for idx, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            assert_golden_close(
                actual_item,
                expected_item,
                path=f"{path}[{idx}]",
                atol=atol,
                rtol=rtol,
            )
        return

    if isinstance(expected, float):
        assert isinstance(actual, numbers.Number), (
            f"{path}: expected numeric, got {type(actual).__name__}"
        )
        assert math.isclose(float(actual), expected, abs_tol=atol, rel_tol=rtol), (
            f"{path}: {actual} != {expected}"
        )
        return

    assert actual == expected, f"{path}: {actual!r} != {expected!r}"
