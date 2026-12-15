"""Fused metric accumulation preserves rounding, graph replay and autograd."""

import pytest
import torch
import warp as wp

from fabrics_sim.taskmaps.lower_joint_limit import LowerJointLimitMap


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("joints", [3, 75])
@pytest.mark.parametrize("broadcast_leaf", [False, True])
def test_diagonal_pullback_matches_separate_products(
    device: str, dtype: torch.dtype, joints: int, broadcast_leaf: bool
) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    wp.init()
    taskmap = LowerJointLimitMap(
        [-1.0] * joints, torch.linspace(0.3, 4.7, joints).tolist(), 4, device
    )
    taskmap.jac_diag = taskmap.jac_diag.to(dtype)
    generator = torch.Generator(device=device).manual_seed(479)
    metric = torch.randn(4, joints, joints, device=device, dtype=dtype, generator=generator)
    metric = metric.transpose(1, 2)  # A dense, noncontiguous leaf metric is valid.
    if broadcast_leaf:
        metric = metric[:1]
    initial = torch.randn(4, joints, joints, device=device, dtype=dtype, generator=generator)
    acc = initial.clone()
    scale = taskmap.jac_diag
    expected = initial + (scale[None, :, None] * metric) * scale[None, None, :]
    taskmap.pullback_metric_into(acc, metric, taskmap.jacobian)
    torch.testing.assert_close(acc, expected, rtol=0, atol=0)

    if device.startswith("cuda"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            taskmap.pullback_metric_into(acc, metric, taskmap.jacobian)
        for _ in range(3):
            metric.mul_(-0.7)
            scale.mul_(0.9)
            acc.copy_(initial)
            graph.replay()
            expected = initial + (scale[None, :, None] * metric) * scale[None, None, :]
            torch.testing.assert_close(acc, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_diagonal_pullback_preserves_gradients(device: str) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    taskmap = LowerJointLimitMap([-1.0, -2.0], [0.3, 1.7], 2, device)
    scale = taskmap.jac_diag.requires_grad_()
    metric = torch.tensor([[[1.0, -0.3], [0.7, 2.0]]] * 2, device=device, requires_grad=True)
    acc = torch.zeros_like(metric)
    taskmap.pullback_metric_into(acc, metric, taskmap.jacobian)
    expected = (scale[None, :, None] * metric) * scale[None, None, :]
    actual_grad = torch.autograd.grad(acc.sum(), (metric, scale), retain_graph=True)
    expected_grad = torch.autograd.grad(expected.sum(), (metric, scale))
    for actual, reference in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
