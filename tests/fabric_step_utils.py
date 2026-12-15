"""Deterministic fabric-only probes, shared by golden generation and regression tests."""

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import warp as wp
from numpy.typing import NDArray

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.integrator.integrators import DisplacementIntegrator
from fabrics_sim.prod.cuda_stream_utils import setup_torch_to_use_warp_streams
from fabrics_sim.utils.utils import capture_fabric, initialize_warp
from fabrics_sim.utils.warp_compat import HAS_NEWTON
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel
from tests.fabric_golden_utils import _make_targets

ROBOTS = ("franka", "kuka_allegro", "droid", "rizon4s_sharpa")
MODES = ("cspace_pos", "arm_pose_other_cspace_pos", "arm_pose_other_torque", "torque")
OUTPUTS = ("metric", "force", "metric_inv", "q_next", "qd_next", "qdd_next")
TIMESTEP = 1.0 / 60.0
BATCH_SIZE = 4
PROBES = ("home", "moving", "near_limits")
KINEMATICS_BACKEND = "newton" if HAS_NEWTON else "warp_sim"
GOLDEN_DIR = Path(__file__).parent / "goldens" / "fabric_steps" / "baseline" / KINEMATICS_BACKEND
REFERENCE_SCHEMA = 2
ReferenceMetadata = dict[str, str | int | float | list[str]]
# (relative, absolute). Positions and velocities use tighter absolute bounds.
STEP_TOLERANCES = {
    "metric": (5e-4, 2e-4),
    "force": (5e-4, 2e-4),
    "metric_inv": (5e-4, 2e-4),
    "q_next": (2e-6, 2e-6),
    "qd_next": (5e-4, 2e-5),
    "qdd_next": (5e-4, 2e-4),
}


@contextmanager
def fabric_runtime(device: str) -> Iterator[None]:
    """Keep Torch and Warp ordered and avoid TF32 changing the reference arithmetic."""
    initialize_warp("fabric_steps_test")
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.cuda.device(device), wp.ScopedDevice(device):
            # Kinematics construction initializes Torch's stream once per device.
            # Do that before choosing the stream shared by all probe operations.
            setup_torch_to_use_warp_streams(verbose=False)
            caller = torch.cuda.current_stream(device)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(caller)
            try:
                with (
                    torch.cuda.stream(stream),
                    wp.ScopedStream(wp.stream_from_torch(stream), sync_exit=True),
                ):
                    yield
            finally:
                caller.wait_stream(stream)
                torch.cuda.set_stream(caller)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


class FabricStepProbe:
    """Exercise the real fabric and integrator without loading a simulator."""

    def __init__(self, robot: str, device: str, *, graph_capturable: bool = True) -> None:
        self.robot = robot
        self.device = device
        self.fabric = GlobalFabric(
            robot + ".yaml", BATCH_SIZE, device, TIMESTEP, graph_capturable=graph_capturable
        )
        self.world = WorldMeshesModel(
            BATCH_SIZE,
            1,
            device,
            world_dict={
                "obstacle": {
                    "type": "box",
                    "env_index": "all",
                    "scaling": "0.15 0.15 0.15",
                    "transform": "0.5 0.0 0.5 0.0 0.0 0.0 1.0",
                }
            },
        )
        ids, indicator, transforms, velocities = self.world.get_object_ids()
        self.q = self.fabric.default_config.clone()
        self.qd = torch.zeros_like(self.q)
        self.qdd = torch.zeros_like(self.q)
        self.targets = _make_targets(self.fabric, self.q)
        self.common = dict(
            batched_cspace_position=self.q,
            batched_cspace_velocity=self.qd,
            object_ids=ids,
            object_indicator=indicator,
            object_transforms=transforms,
            object_velocities=velocities,
            sphere_repulsion_weights=self.fabric.create_sphere_repulsion_weights(),
        )
        self.integrator = DisplacementIntegrator(self.fabric)
        self.natural: dict[str, torch.Tensor] = {}
        self.fabric.register_forward_hook(self.record_natural_form)

    def record_natural_form(
        self,
        module: GlobalFabric,
        inputs: tuple[torch.Tensor, torch.Tensor, float],
        outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        """Retain natural-form outputs as well as the integrated state."""
        self.natural = dict(zip(OUTPUTS[:3], outputs, strict=True))

    def make_inputs(self, index: int) -> dict[str, torch.Tensor]:
        """Generate inputs once; tests replay their saved float32 bits, not an RNG seed."""
        generator = torch.Generator().manual_seed(736 + index)

        def noise(shape: torch.Size) -> torch.Tensor:
            return torch.rand(shape, generator=generator).to(self.device)

        lower = self.fabric.lower_joint_limits()
        upper = self.fabric.upper_joint_limits()
        home = self.fabric.default_config
        if index == 0:
            q = home.clone()
            qd = torch.zeros_like(q)
        elif index == 1:
            q = (home + 0.1 * (noise(home.shape) - 0.5)).clamp(lower, upper)
            qd = 0.2 * (noise(home.shape) - 0.5)
        elif index == 2:
            fraction = torch.where(noise(home.shape) < 0.5, 0.03, 0.97)
            q = lower + (upper - lower) * fraction
            qd = 0.4 * (noise(home.shape) - 0.5)
        else:
            raise ValueError(f"Unknown probe index: {index}")
        targets = _make_targets(self.fabric, q)
        for name, target in targets.items():
            target.add_(0.04 * (noise(target.shape) - 0.5))
        return {"q": q, "qd": qd, **{f"target.{name}": value for name, value in targets.items()}}

    def load_inputs(self, inputs: dict[str, torch.Tensor]) -> None:
        """Write into the same buffers whose addresses were recorded by CUDA capture."""
        expected_keys = {"q", "qd", *(f"target.{name}" for name in self.targets)}
        assert set(inputs) == expected_keys
        self.q.copy_(inputs["q"])
        self.qd.copy_(inputs["qd"])
        for name, target in self.targets.items():
            target.copy_(inputs[f"target.{name}"])

    def eager(self) -> dict[str, torch.Tensor]:
        self.fabric.set_features(self.targets, **self.common)
        outputs = self.integrator.step(self.q, self.qd, self.qdd, TIMESTEP)
        return {**self.natural, **dict(zip(OUTPUTS[3:], outputs, strict=True))}

    def capture(self) -> tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor]]:
        graph, *outputs = capture_fabric(
            self.fabric,
            self.q,
            self.qd,
            self.qdd,
            TIMESTEP,
            self.integrator,
            {"targets": self.targets, "common_inputs": self.common},
            self.device,
        )
        return graph, {**self.natural, **dict(zip(OUTPUTS[3:], outputs, strict=True))}


def reference_directory() -> Path:
    """Select committed references or an explicitly generated same-runtime set."""
    root = os.environ.get("FABRICS_SIM_TEST_GOLDENS")
    if root is not None:
        return Path(root) / KINEMATICS_BACKEND
    return GOLDEN_DIR


def reference_runtime(device: str) -> dict[str, str]:
    """Numerical runtime that qualifies a saved baseline comparison."""
    return {
        "kinematics_backend": KINEMATICS_BACKEND,
        "torch": str(torch.__version__),
        "warp": wp.__version__,
        "newton": version("newton") if HAS_NEWTON else "unused",
        "cuda": str(torch.version.cuda),
        "gpu": torch.cuda.get_device_name(device),
        "compute_capability": ".".join(
            str(value) for value in torch.cuda.get_device_capability(device)
        ),
    }


def validate_reference_runtime(device: str) -> None:
    """Fail with regeneration instructions rather than compare incompatible GPU goldens."""
    expected: ReferenceMetadata = json.loads((GOLDEN_DIR / "metadata.json").read_text())
    directory = reference_directory()
    metadata: ReferenceMetadata = json.loads((directory / "metadata.json").read_text())
    required = {
        "schema_version": REFERENCE_SCHEMA,
        "reference_revision": expected["reference_revision"],
        "batch_size": BATCH_SIZE,
        "timestep": TIMESTEP,
        "robots": list(ROBOTS),
        "modes": list(MODES),
        "probes": list(PROBES),
        "outputs": list(OUTPUTS),
        "executions": ["graph_capturable", "differentiable"],
        **reference_runtime(device),
    }
    if "reference_source_sha256" in expected:
        required["reference_source_sha256"] = expected["reference_source_sha256"]
    mismatches = []
    for name, value in required.items():
        if name not in metadata:
            mismatches.append(f"missing {name}")
        elif metadata[name] != value:
            mismatches.append(f"{name}: reference={metadata[name]!r}, required={value!r}")
    if mismatches:
        raise RuntimeError(
            f"Fabric references in {directory} are not qualified for this runtime/source: "
            + "; ".join(mismatches)
            + ". Generate references on this machine from the approved baseline revision "
            f"{expected['reference_revision']} using tests/goldens/generate_fabric_step_goldens.py "
            "and set FABRICS_SIM_TEST_GOLDENS to its --output-dir. "
            "Match its recorded source fingerprint when present; do not substitute the implementation under test."
        )


def load_arrays(robot: str) -> dict[str, NDArray[np.float32]]:
    with np.load(reference_directory() / f"{robot}.npz", allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def saved_inputs(
    arrays: dict[str, NDArray[np.float32]], index: int, device: str
) -> dict[str, torch.Tensor]:
    prefix = f"inputs.{index}."
    return {
        name.removeprefix(prefix): torch.from_numpy(value).to(device)
        for name, value in arrays.items()
        if name.startswith(prefix)
    }


def assert_same_bits(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    """Compare IEEE-754 bits, including the sign of zero; reject nonfinite results."""
    assert actual.shape == expected.shape, label
    assert actual.dtype == expected.dtype == torch.float32, label
    assert bool(torch.isfinite(actual).all()), label
    assert bool(torch.isfinite(expected).all()), label
    actual_bits = actual.contiguous().view(torch.int32)
    expected_bits = expected.contiguous().view(torch.int32)
    different = int(torch.count_nonzero(actual_bits != expected_bits))
    max_abs = float((actual - expected).abs().max())
    assert different == 0, (
        f"{label}: {different}/{actual.numel()} float32 values differ bitwise; max_abs={max_abs:.9g}"
    )


def assert_step_matches(
    actual: dict[str, torch.Tensor],
    expected: dict[str, torch.Tensor],
    label: str,
    *,
    bitwise: bool,
) -> None:
    """Check every output; account for cancellation in the final force reconstruction."""
    assert set(actual) == set(expected) == set(OUTPUTS), label
    for name in OUTPUTS:
        got, want = actual[name], expected[name]
        field = f"{label}/{name}"
        if bitwise:
            assert_same_bits(got, want, field)
            continue
        assert got.shape == want.shape, field
        assert got.dtype == want.dtype == torch.float32, field
        assert bool(torch.isfinite(got).all()), field
        assert bool(torch.isfinite(want).all()), field
        rtol, atol = STEP_TOLERANCES[name]
        if name == "force":
            # f = -M @ qdd after acceleration limiting. Cancellation can leave
            # a small force even when the products being summed are large.
            # Two float32 dot products may differ by 2*gamma_n*sum(abs(M*qdd)),
            # gamma_n = n*eps/(1-n*eps). Bound this per component, in float64;
            # M, inverse, qdd and the integrated state are checked separately.
            n = want.shape[1]
            eps = torch.finfo(torch.float32).eps
            gamma = n * eps / (1.0 - n * eps)
            products = torch.bmm(
                expected["metric"].double().abs(),
                expected["qdd_next"].double().abs().unsqueeze(2),
            ).squeeze(2)
            bound = atol + rtol * want.double().abs() + 2.0 * gamma * products
            error = (got.double() - want.double()).abs()
            assert bool((error <= bound).all()), (
                f"{field}: max_abs={float(error.max()):.9g}, "
                f"max_error/bound={float((error / bound).max()):.9g}"
            )
        else:
            torch.testing.assert_close(
                got, want, rtol=rtol, atol=atol, msg=lambda detail: f"{field}: {detail}"
            )
