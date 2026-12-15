"""Reference qualification rejects runtime drift and a substituted baseline revision."""

import json
from pathlib import Path

import numpy as np
import pytest

from tests import fabric_step_utils as steps


@pytest.fixture
def references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, steps.ReferenceMetadata, dict[str, str]]:
    directory = tmp_path / "committed" / steps.KINEMATICS_BACKEND
    directory.mkdir(parents=True)
    runtime = {
        "kinematics_backend": steps.KINEMATICS_BACKEND,
        "torch": "torch-version",
        "warp": "warp-version",
        "newton": "newton-version",
        "cuda": "cuda-version",
        "gpu": "reference GPU",
        "compute_capability": "8.6",
    }
    metadata: steps.ReferenceMetadata = {
        "schema_version": steps.REFERENCE_SCHEMA,
        "reference_revision": "unoptimized-baseline",
        "batch_size": steps.BATCH_SIZE,
        "timestep": steps.TIMESTEP,
        "robots": list(steps.ROBOTS),
        "modes": list(steps.MODES),
        "probes": list(steps.PROBES),
        "outputs": list(steps.OUTPUTS),
        "executions": ["graph_capturable", "differentiable"],
        **runtime,
    }
    (directory / "metadata.json").write_text(json.dumps(metadata))
    monkeypatch.setattr(steps, "GOLDEN_DIR", directory)
    monkeypatch.setattr(steps, "reference_runtime", lambda device: runtime)
    monkeypatch.delenv("FABRICS_SIM_TEST_GOLDENS", raising=False)
    return directory, metadata, runtime


def test_matching_committed_reference_runtime_is_accepted(
    references: tuple[Path, steps.ReferenceMetadata, dict[str, str]],
) -> None:
    steps.validate_reference_runtime("cuda:0")


@pytest.mark.parametrize("field", ("torch", "warp", "newton", "cuda", "gpu", "compute_capability"))
def test_runtime_drift_requires_a_same_runtime_baseline(
    references: tuple[Path, steps.ReferenceMetadata, dict[str, str]], field: str
) -> None:
    _, _, runtime = references
    runtime[field] = "different runtime"
    with pytest.raises(RuntimeError, match=f"{field}:.*FABRICS_SIM_TEST_GOLDENS"):
        steps.validate_reference_runtime("cuda:0")


def test_old_metadata_schema_fails_with_regeneration_instructions(
    references: tuple[Path, steps.ReferenceMetadata, dict[str, str]],
) -> None:
    directory, metadata, _ = references
    metadata["schema_version"] = 1
    del metadata["compute_capability"]
    (directory / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match="missing compute_capability.*unoptimized-baseline"):
        steps.validate_reference_runtime("cuda:0")


@pytest.mark.parametrize("fingerprint", (None, "different-source", "approved-source"))
def test_override_requires_approved_source_fingerprint(
    references: tuple[Path, steps.ReferenceMetadata, dict[str, str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fingerprint: str | None,
) -> None:
    committed, metadata, _ = references
    metadata["reference_source_sha256"] = "approved-source"
    (committed / "metadata.json").write_text(json.dumps(metadata))
    directory = tmp_path / "generated" / steps.KINEMATICS_BACKEND
    directory.mkdir(parents=True)
    if fingerprint is None:
        del metadata["reference_source_sha256"]
    else:
        metadata["reference_source_sha256"] = fingerprint
    (directory / "metadata.json").write_text(json.dumps(metadata))
    monkeypatch.setenv("FABRICS_SIM_TEST_GOLDENS", str(directory.parent))
    if fingerprint == "approved-source":
        steps.validate_reference_runtime("cuda:0")
    else:
        with pytest.raises(RuntimeError, match="reference_source_sha256"):
            steps.validate_reference_runtime("cuda:0")


@pytest.mark.parametrize("correct_revision", (False, True))
def test_explicit_same_runtime_references_must_use_the_pinned_baseline(
    references: tuple[Path, steps.ReferenceMetadata, dict[str, str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    correct_revision: bool,
) -> None:
    _, metadata, runtime = references
    runtime["gpu"] = "another GPU"
    directory = tmp_path / "generated" / steps.KINEMATICS_BACKEND
    directory.mkdir(parents=True)
    metadata.update(runtime)
    if not correct_revision:
        metadata["reference_revision"] = "optimization-branch"
    (directory / "metadata.json").write_text(json.dumps(metadata))
    np.savez_compressed(directory / "franka.npz", probe=np.array([7], dtype=np.float32))
    monkeypatch.setenv("FABRICS_SIM_TEST_GOLDENS", str(directory.parent))
    if correct_revision:
        steps.validate_reference_runtime("cuda:0")
        np.testing.assert_array_equal(steps.load_arrays("franka")["probe"], [7])
    else:
        with pytest.raises(RuntimeError, match="reference_revision.*optimization-branch"):
            steps.validate_reference_runtime("cuda:0")
