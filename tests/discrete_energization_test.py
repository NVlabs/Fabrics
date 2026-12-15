"""Finite-step energy correction must not inject energy during geometric turns."""

import pytest
import torch

from fabrics_sim.integrator.discrete_energization import discrete_geometric_acceleration


@pytest.mark.parametrize("dt", [0.005, 0.02])
def test_large_turn_preserves_quadratic_energy(dt: float) -> None:
    velocity = torch.tensor([[2.0, 0.0], [0.0, 3.0]])
    acceleration = torch.tensor([[0.0, 10000.0], [-20000.0, 0.0]])
    metric = torch.diag(torch.tensor([2.0, 3.0])).expand(2, -1, -1)
    corrected = discrete_geometric_acceleration(velocity, acceleration, metric, dt)
    after = velocity + dt * corrected

    def energy(v: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bi,bij,bj->b", v, metric, v)

    torch.testing.assert_close(energy(after), energy(velocity))
    assert after[0, 1] > 0 and after[1, 0] < 0
    # A large collision turn must be able to reverse approach, not saturate at 90 degrees.
    assert torch.all((after * velocity).sum(1) < 0)


def test_zero_geometry_and_unenergized_dimensions_are_unchanged() -> None:
    velocity = torch.tensor([[1.0, 2.0], [0.0, 2.0], [0.0, 0.0]])
    acceleration = torch.tensor([[0.0, 0.0], [0.0, 3.0], [0.0, 0.0]])
    metric = torch.diag(torch.tensor([1.0, 0.0])).expand(3, -1, -1)
    actual = discrete_geometric_acceleration(velocity, acceleration, metric, 0.005)
    torch.testing.assert_close(actual, acceleration)
    assert torch.isfinite(actual).all()


def test_small_step_converges_to_continuous_geometry() -> None:
    velocity = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    acceleration = torch.tensor([[0.0, 2.0]], dtype=torch.float64)
    metric = torch.eye(2, dtype=torch.float64).unsqueeze(0)
    result = discrete_geometric_acceleration(velocity, acceleration, metric, 1e-7)
    torch.testing.assert_close(result, acceleration, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_capture_replays_changing_inputs() -> None:
    velocity = torch.tensor([[1.0, 0.0]], device="cuda")
    acceleration = torch.tensor([[0.0, 10000.0]], device="cuda")
    metric = torch.eye(2, device="cuda").unsqueeze(0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            discrete_geometric_acceleration(velocity, acceleration, metric, 0.005)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = discrete_geometric_acceleration(velocity, acceleration, metric, 0.005)
    for magnitude in [1.0, 10.0, 0.0]:
        velocity[0, 0] = magnitude
        graph.replay()
        expected = discrete_geometric_acceleration(velocity, acceleration, metric, 0.005)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(
            (velocity + 0.005 * result).square().sum(), velocity.square().sum()
        )
