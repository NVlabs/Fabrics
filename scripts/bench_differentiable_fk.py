"""Time eager FK forward/backward with gradients, including model/workspace setup.

Run this same script with PYTHONPATH pointing at each source checkout to compare
revisions. CUDA graphs are disabled because this measures differentiable training.
"""

import argparse
import json
import statistics
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch
import warp as wp
import yaml

import fabrics_sim
from fabrics_sim.prod.kinematics import KinematicsBase
from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotFrameOriginsTaskMap
from fabrics_sim.utils.path_utils import get_robot_config_path, get_robot_urdf_path
from fabrics_sim.utils.warp_compat import HAS_NEWTON


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="kuka_allegro.yaml")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch < 1 or args.warmups < 0 or args.iterations < 1:
        parser.error("batch and iterations must be positive; warmups must be nonnegative")
    source = Path(fabrics_sim.__file__).resolve().parents[2]
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    subprocess.run(
        ["git", "-C", str(source), "diff", "--exit-code", "HEAD", "--", "src"], check=True
    )
    device = "cuda:0"
    wp.init()
    with open(get_robot_config_path(args.robot)) as stream:
        config = yaml.safe_load(stream)["robot"]
    urdf = get_robot_urdf_path(config["asset_tree"], config["robot_dir_name"], config["robot_name"])
    frames = [
        frame
        for part in config["body_parts"]
        if part["type"] == "arm"
        for frame in part["palm_control_point_frames"]
    ]
    taskmap = RobotFrameOriginsTaskMap(urdf, frames, args.batch, device)
    dimension = taskmap.robot_kinematics.cspace_dim
    q = torch.linspace(-0.2, 0.2, dimension, device=device).repeat(args.batch, 1).requires_grad_()
    weights = torch.linspace(0.1, 1.0, len(frames) * 3, device=device)
    builds = 0
    original = KinematicsBase.__init__

    def count_build(
        kin: KinematicsBase, urdf_path: str, batch_size: int, device: str, verbose: bool
    ) -> None:
        nonlocal builds
        builds += 1
        original(kin, urdf_path, batch_size, device, verbose)

    samples = []
    with patch.object(KinematicsBase, "__init__", count_build):
        for index in range(args.warmups + args.iterations):
            q.grad = None
            torch.cuda.synchronize()
            start = time.perf_counter()
            position, jacobian = taskmap(q, None)
            loss = (position * weights).sum()
            torch.cuda.synchronize()
            forward_end = time.perf_counter()
            gradient = torch.autograd.grad(loss, q)[0]
            torch.cuda.synchronize()
            end = time.perf_counter()
            if index >= args.warmups:
                samples.append(
                    {
                        "forward_ms": 1000 * (forward_end - start),
                        "backward_ms": 1000 * (end - forward_end),
                        "total_ms": 1000 * (end - start),
                    }
                )
    assert all(bool(torch.isfinite(value).all()) for value in (position, jacobian, gradient))
    result = {
        "robot": args.robot,
        "batch": args.batch,
        "frames": frames,
        "source": str(source),
        "revision": revision,
        "torch": str(torch.__version__),
        "warp": wp.__version__,
        "newton": version("newton") if HAS_NEWTON else "unused",
        "gpu": torch.cuda.get_device_name(device),
        "cuda_graph": False,
        "warmups": args.warmups,
        "iterations": args.iterations,
        "model_builds_during_forward": builds,
        "median_ms": {
            name: statistics.median(sample[name] for sample in samples) for name in samples[0]
        },
        "samples": samples,
        "position_first_env": position[0].detach().cpu().tolist(),
        "gradient_first_env": gradient[0].cpu().tolist(),
        "gradient_norm": float(gradient.norm()),
        "finite_outputs": True,
    }
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("DIFFERENTIABLE_FK_RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
