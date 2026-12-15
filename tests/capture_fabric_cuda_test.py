"""Two fabric graphs captured on one caller-owned CUDA stream replay in order like eager steps.

The mocked stream test pins the structure of ``capture_fabric``; this one runs the real thing:
Warp work in ``set_features`` (a kernel over a Torch-owned buffer) and Torch work in the
integrator (a cuBLAS matmul, so both graphs touch the shared BLAS workspace of the stream).
"""

import pytest
import torch

wp = pytest.importorskip("warp")

from fabrics_sim.utils.utils import capture_fabric, initialize_warp  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

N = 64
STEPS = 4


@wp.kernel
def _scale_shift(target: wp.array(dtype=float), gain: float, out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = target[i] * gain + 1.0


class _WarpFeatureFabric:
    """Stand-in fabric: ``set_features`` is one Warp kernel over a Torch buffer."""

    def __init__(self, gain: float, mixing: torch.Tensor, device: str):
        self.gain = gain
        self.mixing = mixing
        self.feature = torch.zeros(N, device=device)

    def set_features(self, target: torch.Tensor) -> None:
        wp.launch(
            _scale_shift,
            dim=N,
            inputs=[
                wp.from_torch(target, dtype=wp.float32),
                self.gain,
                wp.from_torch(self.feature, dtype=wp.float32),
            ],
            device=str(target.device),
        )


class _MatmulIntegrator:
    """Stand-in integrator: reads the Warp-written feature through a cuBLAS matmul."""

    def __init__(self, fabric: _WarpFeatureFabric):
        self.fabric = fabric

    def step(self, q, qd, qdd, timestep):
        acc = (self.fabric.feature @ self.fabric.mixing).unsqueeze(0)
        qd_new = qd + timestep * acc
        q_new = q + timestep * qd_new
        return q_new, qd_new, acc


def _fabric_pair(gain: float, device: str, generator: torch.Generator):
    """A captured fabric and an eager twin with identical weights and separate buffers."""
    noise = torch.randn(N, N, device=device, generator=generator)
    mixing = torch.eye(N, device=device) + 0.01 * noise
    captured = _WarpFeatureFabric(gain, mixing, device)
    eager = _WarpFeatureFabric(gain, mixing.clone(), device)
    return captured, eager


def _fill(target: torch.Tensor, step: int, seed: int) -> None:
    target.copy_(torch.linspace(0.0, 1.0, N, device=target.device) * (step + 1) + seed)


def test_two_graphs_on_one_caller_stream_replay_in_order_like_eager_steps() -> None:
    device = f"cuda:{torch.cuda.current_device()}"
    initialize_warp("capture_fabric_cuda_test")
    generator = torch.Generator(device=device).manual_seed(11)
    stream = torch.cuda.Stream(device=device)
    timestep = 0.02

    graphs = []
    for seed, gain in enumerate((0.5, 2.0)):
        captured, eager = _fabric_pair(gain, device, generator)
        target = torch.zeros(N, device=device)
        q = torch.zeros(1, N, device=device)
        qd = torch.zeros(1, N, device=device)
        qdd = torch.zeros(1, N, device=device)
        _fill(target, 0, seed)
        graph, q_new, qd_new, qdd_new = capture_fabric(
            captured,
            q,
            qd,
            qdd,
            timestep,
            _MatmulIntegrator(captured),
            [target],
            device,
            capture_stream=stream,
        )
        graphs.append(
            dict(
                graph=graph,
                target=target,
                q=q,
                qd=qd,
                outputs=(q_new, qd_new, qdd_new),
                eager=eager,
                eager_integrator=_MatmulIntegrator(eager),
                seed=seed,
            )
        )

    # Both graphs are alive; replay them alternately on the shared stream with fresh inputs
    # and compare every step against the eager twin driven with the same state. The caller
    # owns the ordering on a shared stream: inputs written on the current stream must be
    # visible to the replay, and the replay must finish before the current stream reads.
    main = torch.cuda.current_stream(device)
    for step in range(STEPS):
        for g in graphs:
            _fill(g["target"], step, g["seed"])
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                g["graph"].replay()
            main.wait_stream(stream)

            # The eager twin runs Warp and Torch on the same stream so its own two libraries
            # are ordered the way capture_fabric orders them inside the graph.
            with wp.ScopedStream(wp.stream_from_torch(main)):
                g["eager"].set_features(g["target"])
                expected = g["eager_integrator"].step(g["q"], g["qd"], None, timestep)
            torch.cuda.synchronize(device)
            for got, want in zip(g["outputs"], expected):
                torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)
            # Feed the graph's own outputs back as the next state, as a controller loop would.
            g["q"].copy_(g["outputs"][0])
            g["qd"].copy_(g["outputs"][1])
