"""Source-format-independent fabric behavior probes for the USD migration."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import warp as wp
import yaml

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.utils.path_utils import get_robot_config_path
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel
from tests.controller_golden_utils import TIMESTEP, joint_targets

USD_CORE_ROBOTS = ("franka", "kuka_allegro", "droid", "rizon4s_sharpa")
GOLDEN_DIR = Path(__file__).parent / "goldens" / "usd_behavior"


def assert_behavior_close(name: str, actual: np.ndarray, expected: np.ndarray) -> None:
    result, reference = torch.from_numpy(actual), torch.from_numpy(expected)
    assert result.shape == reference.shape, name
    assert torch.isfinite(result).all() and torch.isfinite(reference).all(), name
    if name == "force":
        # Finite differences amplify frame roundoff at near-zero components.
        # Bound both the total and largest error for each environment and state.
        difference = result - reference
        error_l2 = torch.linalg.vector_norm(difference, dim=-1)
        error_peak = difference.abs().amax(dim=-1)
        bound_l2 = 2e-4 + 5e-4 * torch.linalg.vector_norm(reference, dim=-1)
        bound_peak = 2e-4 + 5e-4 * reference.abs().amax(dim=-1)
        assert (error_l2 <= bound_l2).all(), f"force L2 errors {error_l2} exceed {bound_l2}"
        assert (error_peak <= bound_peak).all(), (
            f"force peak errors {error_peak} exceed {bound_peak}"
        )
    elif name in ("metric", "rollout_q", "rollout_qd"):
        torch.testing.assert_close(result, reference, atol=2e-4, rtol=5e-4, msg=name)
    elif name in ("body_points", "palms"):
        torch.testing.assert_close(result, reference, atol=2e-5, rtol=2e-5, msg=name)
    else:
        raise ValueError(name)


def make_core_fabric(robot: str, device: str) -> GlobalFabric:
    """Build the fabric whose kinematic behavior the references record.

    File-based overrides also run on the pre-migration URDF implementation,
    providing an independent source for the stored behavior references.
    """
    config = yaml.safe_load(Path(get_robot_config_path(robot + ".yaml")).read_text())["robot"]
    params = GlobalFabric.load_merged_params(
        config["fabric_params_filename"], config.get("fabric_params_base_filename")
    )
    config["constraints"] = []
    config.pop("fabric_params_base_filename", None)
    with TemporaryDirectory(prefix="fabric-golden-") as directory:
        root = Path(directory)
        params_path = root / "params.yaml"
        params_path.write_text(yaml.safe_dump({"fabric_params": params}))
        config["fabric_params_filename"] = str(params_path)
        config_path = root / "robot.yaml"
        config_path.write_text(yaml.safe_dump({"robot": config}))
        return GlobalFabric(str(config_path), 2, device, TIMESTEP, graph_capturable=True)


def core_outputs(
    fabric: GlobalFabric, probes: dict[str, np.ndarray], *, captured: bool
) -> dict[str, np.ndarray]:
    device = fabric.device
    q = torch.as_tensor(probes["q"][0], device=device).clone()
    qd = torch.as_tensor(probes["qd"][0], device=device).clone()
    fabric.set_action_mode("cspace_pos")
    targets = joint_targets(fabric, fabric.default_config)
    world = WorldMeshesModel(fabric.batch_size, 1, device, world_filename=None)
    ids, indicators, transforms, velocities = world.get_object_ids()
    common = {
        "batched_cspace_position": q,
        "batched_cspace_velocity": qd,
        "object_ids": ids,
        "object_indicator": indicators,
        "object_transforms": transforms,
        "object_velocities": velocities,
        "sphere_repulsion_weights": fabric.create_sphere_repulsion_weights(),
    }

    def evaluate() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fabric.set_features(targets, **common)
        return fabric.eval_natural(q, qd, TIMESTEP)

    if captured:
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
            evaluate()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                metric, force, _ = evaluate()
        torch.cuda.current_stream(device).wait_stream(stream)
    results: dict[str, list[torch.Tensor]] = {
        key: [] for key in ("metric", "force", "body_points", "palms")
    }
    for position, velocity in zip(probes["q"], probes["qd"], strict=True):
        q.copy_(torch.as_tensor(position, device=device))
        qd.copy_(torch.as_tensor(velocity, device=device))
        if captured:
            graph.replay()
        else:
            metric, force, _ = evaluate()
        results["metric"].append(metric.detach().cpu().clone())
        results["force"].append(force.detach().cpu().clone())
        results["body_points"].append(
            fabric.get_taskmap_position("body_points").detach().cpu().clone()
        )
        palms = []
        for part in fabric.arm_parts:
            pose = fabric.get_palm_pose(q, "euler_zyx", arm_name=part["name"])
            # Compare continuous orientation encodings at the +/-pi boundary.
            palms.append(torch.cat((pose[:, :3], pose[:, 3:].sin(), pose[:, 3:].cos()), dim=-1))
        results["palms"].append(torch.stack(palms).detach().cpu().clone())
    return {key: torch.stack(values).numpy() for key, values in results.items()}
