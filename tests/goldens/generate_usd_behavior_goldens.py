"""Record reviewed source-format behavior before a USD conversion or asset update."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from tests.controller_golden_utils import TIMESTEP, controller_trajectory, state_probes
from tests.fabric_golden_utils import DEFAULT_DEVICE, initialize_runtime
from tests.usd_behavior_golden_utils import (
    GOLDEN_DIR,
    USD_CORE_ROBOTS,
    core_outputs,
    make_core_fabric,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--output", type=Path, default=GOLDEN_DIR)
    args = parser.parse_args()

    torch.cuda.set_device(args.device)
    initialize_runtime(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "source_format": "urdf",
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "timestep": TIMESTEP,
        "momentum": False,
        "constraints": [],
        "robots": {},
    }
    for robot in USD_CORE_ROBOTS:
        fabric = make_core_fabric(robot, args.device)
        assert Path(fabric.urdf_path).suffix == ".urdf", fabric.urdf_path
        probes = state_probes(fabric)
        values = {
            **probes,
            **core_outputs(fabric, probes, captured=False),
            **controller_trajectory(fabric, captured=False),
        }
        assert all(np.isfinite(value).all() for value in values.values()), robot
        np.savez_compressed(args.output / f"{robot}.npz", **values)
        manifest["robots"][robot] = {
            "joint_names": list(fabric.joint_names),
            "collision_sphere_frames": list(fabric.collision_sphere_frames),
            "collision_sphere_radii": torch.as_tensor(fabric.collision_sphere_radii).cpu().tolist(),
            "arm_names": [part["name"] for part in fabric.arm_parts],
        }
        print("Recorded", robot, fabric.urdf_path, flush=True)
        del fabric
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
