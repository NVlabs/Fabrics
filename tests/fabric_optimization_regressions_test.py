"""CPU regressions for differentiable steps and specialized taskmap pullbacks."""

import pytest
import torch
import warp as wp

from fabrics_sim.energy.euclidean_energy import EuclideanEnergy
from fabrics_sim.fabric_terms.spring_attractor import SpringAttractor
from fabrics_sim.fabrics.fabric import BaseFabric
from fabrics_sim.taskmaps.maps_base import BaseMap
from fabrics_sim.taskmaps.slice_taskmap import SliceMap


class SquareMap(BaseMap):
    def forward_position(
        self, q: torch.Tensor, features: None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return q.square(), torch.diag_embed(2 * q)


def make_differentiable_fabric(
    taskmap: BaseMap | None = None, *, device: str = "cpu"
) -> BaseFabric:
    wp.init()
    fabric = BaseFabric(
        device,
        1,
        1 / 60,
        None,
        fabric_params={
            "joint_limits": {"acceleration": [10, 10], "jerk": [100, 100], "active": False},
            "cspace_damping": {"gain": 0},
            "speed_control": {"active": False},
        },
        graph_capturable=False,
    )
    fabric.root_metrics = torch.zeros(1, 2, 2, device=device)
    fabric.root_energy_metrics = torch.zeros(1, 2, 2, device=device)
    fabric.root_geometric_forces = torch.zeros(1, 2, device=device)
    fabric.root_potential_forces = torch.zeros(1, 2, device=device)
    fabric.root_energy_forces = torch.zeros(1, 2, device=device)
    fabric.energies = torch.zeros(1, 1, device=device)
    if taskmap is None:
        taskmap = SquareMap(device)
    fabric.add_taskmap("square", taskmap, graph_capturable=False)
    fabric.add_fabric(
        "square",
        "spring",
        SpringAttractor({"mass": 1, "stiffness": 2, "damping": 3, "toggle": 1}, device, False),
    )
    fabric.add_energy("square", "energy", EuclideanEnergy(1, 2, device))
    fabric.fabrics_features["square"]["spring"] = torch.zeros(1, 2, device=device)
    return fabric


class TrainableSquareMap(SquareMap):
    def __init__(self) -> None:
        super().__init__("cpu")
        self.scale = torch.nn.Parameter(torch.tensor([0.9, 1.1]))

    def forward_position(
        self, q: torch.Tensor, features: None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (self.scale * q).square(), torch.diag_embed(2 * self.scale.square() * q)


def test_retained_forwards_preserve_parameter_gradients_without_input_gradients() -> None:
    observations = (
        (torch.tensor([[0.4, 0.7]]), torch.tensor([[0.1, -0.2]])),
        (torch.tensor([[0.5, 0.8]]), torch.tensor([[-0.3, 0.4]])),
    )
    expected = torch.zeros(2)
    for q, qd in observations:
        taskmap = TrainableSquareMap()
        outputs = make_differentiable_fabric(taskmap)(q, qd, 1 / 60)
        loss = sum(value.square().sum() for value in outputs)
        expected += torch.autograd.grad(loss, taskmap.scale)[0]

    taskmap = TrainableSquareMap()
    fabric = make_differentiable_fabric(taskmap)
    losses = []
    for q, qd in observations:
        assert not q.requires_grad and not qd.requires_grad
        losses.append(sum(value.square().sum() for value in fabric(q, qd, 1 / 60)))
    actual = torch.autograd.grad(sum(losses), taskmap.scale)[0]
    torch.testing.assert_close(actual, expected)


class AccuratePullbackMap(SquareMap):
    def pullback_metric(self, leaf_metric: torch.Tensor, jac: torch.Tensor) -> torch.Tensor:
        return (jac.double().transpose(1, 2) @ leaf_metric.double() @ jac.double()).float()

    def pullback_force(self, leaf_force: torch.Tensor, jac: torch.Tensor) -> torch.Tensor:
        return (jac.double().transpose(1, 2) @ leaf_force.double().unsqueeze(2)).squeeze(2).float()


def test_accumulation_preserves_custom_pullback_precision() -> None:
    taskmap = AccuratePullbackMap("cpu")
    jac = torch.tensor([[[1.0000001192092896], [1.0]]])
    metric = torch.diag_embed(torch.tensor([[1e8, -1e8]]))
    force = torch.tensor([[1e8, -1e8]])
    metric_acc = torch.full((1, 1, 1), 3.25)
    force_acc = torch.full((1, 1), 3.25)
    expected_metric = metric_acc + taskmap.pullback_metric(metric, jac)
    expected_force = force_acc + taskmap.pullback_force(force, jac)
    taskmap.pullback_metric_into(metric_acc, metric, jac)
    taskmap.pullback_force_into(force_acc, force, jac)
    torch.testing.assert_close(metric_acc, expected_metric, rtol=0, atol=0)
    torch.testing.assert_close(force_acc, expected_force, rtol=0, atol=0)


@pytest.mark.parametrize("differentiate", ("q", "qd", "both"))
def test_nonlinear_fabric_step_preserves_input_gradients(differentiate: str) -> None:
    fabric = make_differentiable_fabric()
    # A second independent backward must not retain a graph from the first step.
    for offset in (0.0, 0.1):
        q = torch.tensor([[0.4 + offset, 0.7]], requires_grad=differentiate != "qd")
        qd = torch.tensor([[0.1, -0.2]], requires_grad=differentiate != "q")
        metric, force, inverse = fabric(q, qd, 1 / 60)
        inputs = [value for value in (q, qd) if value.requires_grad]
        grads = torch.autograd.grad(metric.sum() + force.sum() + inverse.sum(), inputs)
        for grad in grads:
            assert torch.isfinite(grad).all()
            assert torch.count_nonzero(grad) == grad.numel()


def test_fabric_can_leave_inference_mode_between_steps() -> None:
    fabric = make_differentiable_fabric()
    q = torch.tensor([[0.4, 0.7]])
    qd = torch.tensor([[0.1, -0.2]])
    with torch.inference_mode():
        fabric(q, qd, 1 / 60)
    expected = make_differentiable_fabric()(q, qd, 1 / 60)
    for actual, reference in zip(fabric(q, qd, 1 / 60), expected, strict=True):
        torch.testing.assert_close(actual, reference)


@pytest.mark.parametrize("indices", ([2, 0], [2, 2, 0], [-1, 0]))
def test_slice_pullbacks_match_dense_jacobian(indices: list[int]) -> None:
    taskmap = SliceMap(indices, "cpu")
    q = torch.tensor([[0.25, -0.5, 0.75], [1.0, -1.5, 2.0]])
    _, jac = taskmap(q, None)
    d = len(indices)
    metric = torch.arange(1, 2 * d * d + 1, dtype=torch.float32).reshape(2, d, d)
    force = torch.arange(1, 2 * d + 1, dtype=torch.float32).reshape(2, d)
    expected_metric = jac.transpose(1, 2) @ metric @ jac
    expected_force = (jac.transpose(1, 2) @ force.unsqueeze(2)).squeeze(2)
    torch.testing.assert_close(taskmap.pullback_metric(metric, jac), expected_metric)
    torch.testing.assert_close(taskmap.pullback_force(force, jac), expected_force)
    metric_acc = torch.full_like(expected_metric, 0.5)
    force_acc = torch.full_like(expected_force, 0.5)
    taskmap.pullback_metric_into(metric_acc, metric, jac)
    taskmap.pullback_force_into(force_acc, force, jac)
    torch.testing.assert_close(metric_acc, expected_metric + 0.5)
    torch.testing.assert_close(force_acc, expected_force + 0.5)
    torch.testing.assert_close(taskmap.map_velocity(q, jac), (jac @ q.unsqueeze(2)).squeeze(2))
