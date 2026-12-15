"""Generate full float32 fabric-step references from an explicitly selected baseline."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

import fabrics_sim
from tests.fabric_step_utils import (
    BATCH_SIZE,
    KINEMATICS_BACKEND,
    MODES,
    OUTPUTS,
    PROBES,
    REFERENCE_SCHEMA,
    ROBOTS,
    TIMESTEP,
    FabricStepProbe,
    fabric_runtime,
    reference_runtime,
)


def source_sha256(source: Path) -> str:
    """Fingerprint source contents, including uncommitted and untracked files."""
    paths = subprocess.check_output(
        [
            "git",
            "-C",
            str(source),
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            "src",
        ]
    ).split(b"\0")
    digest = hashlib.sha256()
    for name in sorted(set(paths) - {b""}):
        path = source / name.decode()
        digest.update(name + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest() if path.exists() else b"deleted")
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-revision", required=True)
    parser.add_argument(
        "--reference-source-sha256",
        help="Explicit fingerprint for an approved uncommitted source baseline",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    source = Path(fabrics_sim.__file__).resolve().parents[2]
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != args.reference_revision:
        raise ValueError(
            f"Imported fabrics_sim is {revision} in {source}, not the requested revision"
        )
    fingerprint = source_sha256(source)
    if args.reference_source_sha256 is not None:
        if fingerprint != args.reference_source_sha256:
            raise ValueError("Imported source does not match the requested SHA-256 fingerprint")
    else:
        subprocess.run(
            ["git", "-C", str(source), "diff", "--exit-code", "HEAD", "--", "src"], check=True
        )
        untracked = subprocess.check_output(
            ["git", "-C", str(source), "ls-files", "--others", "--exclude-standard", "--", "src"]
        )
        if untracked:
            raise ValueError("Untracked source requires an explicit SHA-256 fingerprint")
    output_dir = args.output_dir / KINEMATICS_BACKEND
    output_dir.mkdir(parents=True, exist_ok=True)
    with fabric_runtime(args.device):
        for robot in ROBOTS:
            probes = [
                FabricStepProbe(robot, args.device, graph_capturable=capturable)
                for capturable in (True, False)
            ]
            arrays = {}
            inputs = [probes[0].make_inputs(index) for index in range(len(PROBES))]
            for index, values in enumerate(inputs):
                for name, value in values.items():
                    arrays[f"inputs.{index}.{name}"] = value.detach().cpu().numpy().copy()
            for probe in probes:
                prefix = "" if probe.fabric.graph_capturable else "differentiable."
                for mode in MODES:
                    probe.fabric.set_action_mode(mode)
                    for index, values in enumerate(inputs):
                        probe.load_inputs(values)
                        result = probe.eager()
                        for name in OUTPUTS:
                            value = result[name].detach().cpu().numpy().copy()
                            if not np.isfinite(value).all():
                                raise ValueError(
                                    f"Nonfinite reference: {robot}/{mode}/{index}/{name}"
                                )
                            arrays[f"{prefix}{mode}.{index}.{name}"] = value
            np.savez_compressed(output_dir / f"{robot}.npz", **arrays)
            print(f"Saved {robot}", flush=True)
    metadata = {
        "schema_version": REFERENCE_SCHEMA,
        "reference_revision": revision,
        "reference_source_sha256": fingerprint,
        **reference_runtime(args.device),
        "batch_size": BATCH_SIZE,
        "timestep": TIMESTEP,
        "robots": list(ROBOTS),
        "modes": list(MODES),
        "probes": list(PROBES),
        "outputs": list(OUTPUTS),
        "executions": ["graph_capturable", "differentiable"],
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
