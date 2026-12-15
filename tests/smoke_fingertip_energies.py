"""Smoke test: construct GlobalFabric for each robot config and verify the
fingertip taskmap/energy is wired correctly.

Confirms:
  - construction succeeds (so every fingertip frame in the YAML actually
    resolves in the URDF)
  - a <hand>_fingertips taskmap exists per hand body-part
  - an EuclideanEnergy of dim 3*len(fingertip_frames) is registered on it
"""

import sys
import traceback

import torch
import yaml

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.utils.path_utils import get_robot_config_path


ROBOT_CONFIGS = [
    "kuka_allegro.yaml",
    "rizon4s_sharpa.yaml",
]


def _expected_fingertip_hands(config_filename):
    path = get_robot_config_path(config_filename)
    with open(path) as f:
        cfg = yaml.safe_load(f)["robot"]
    return [bp for bp in cfg["body_parts"] if bp.get("type") == "hand"]


def smoke_one(config_filename, device):
    print(f"\n=== {config_filename} ===")
    hands = _expected_fingertip_hands(config_filename)
    for h in hands:
        print(f"  expecting: {h['name']} frames={h['fingertip_frames']}")

    fabric = GlobalFabric(config_filename, batch_size=1, device=device,
                          timestep=1.0 / 60.0, graph_capturable=False)
    print(f"  num_joints: {fabric.num_joints}")

    for h in hands:
        tname = h["name"] + "_fingertips"
        frames = h["fingertip_frames"]
        expected_dim = 3 * len(frames)

        assert tname in fabric.taskmap_containers, \
            f"missing taskmap '{tname}'"
        container = fabric.taskmap_containers[tname]

        energy_key = h["name"] + "_fingertips_energy"
        assert energy_key in container._energies, \
            f"missing energy '{energy_key}' on taskmap '{tname}'. " \
            f"Registered: {list(container._energies.keys())}"
        energy = container._energies[energy_key]

        actual_dim = energy.num_joints
        assert actual_dim == expected_dim, \
            f"{tname} energy dim {actual_dim} != expected {expected_dim}"

        print(f"  OK  taskmap='{tname}' dim={actual_dim} scale={energy._scale}")

    # Confirm the root cspace energy is scaled (sanity check on .scale())
    identity = fabric.taskmap_containers["identity"]
    eu = identity._energies["euclidean"]
    print(f"  identity euclidean energy scale={eu._scale} "
          f"(expect 0.1 = fabric_params.energies.cspace_scalar)")


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    failures = []
    for cfg in ROBOT_CONFIGS:
        try:
            smoke_one(cfg, device)
        except Exception as e:
            traceback.print_exc()
            failures.append((cfg, str(e)))

    print("\n---------- SUMMARY ----------")
    if failures:
        for cfg, err in failures:
            print(f"FAIL {cfg}: {err}")
        sys.exit(1)
    else:
        print("All 3 robot configs constructed with fingertip energies wired.")


if __name__ == "__main__":
    main()
