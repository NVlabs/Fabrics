"""Diagonal force evaluation must preserve the original dense product."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
import yaml

from fabrics_sim.fabric_terms.joint_limit_repulsion import JointLimitRepulsion
from fabrics_sim.fabric_terms.spring_attractor import SpringAttractor
from fabrics_sim.fabrics.taskmap_container import TaskmapContainer
from fabrics_sim.taskmaps.identity import IdentityMap
from fabrics_sim.utils.path_utils import get_params_path


@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("forcing", [False, True])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("term_type", [JointLimitRepulsion])
def test_limit_force_matches_dense_product(
    captured: bool, forcing: bool, gated: bool, term_type: type[JointLimitRepulsion]
) -> None:
    with (Path(get_params_path()) / "global_fabric_params.yaml").open() as stream:
        params = deepcopy(yaml.safe_load(stream)["fabric_params"]["joint_limit_repulsion"])
    params["velocity_gate"] = gated
    term = term_type(forcing, params, "cpu", captured)
    q = torch.tensor([[0.0, 0.005, 0.5], [0.1, 0.8, 1.0]])
    for sign in (1.0, -1.0):
        qd = sign * torch.tensor([[-0.1, 0.0, 0.2], [0.4, -0.6, 0.0]])
        metric, force = term(q, qd, None)
        if forcing:
            acceleration = params["soft_relu_gain"] - (qd <= 0) * params["damping_gain"] * qd
        else:
            acceleration = (qd * qd).sum(dim=1, keepdim=True) * params["soft_relu_gain"]
            acceleration = acceleration.expand_as(qd)
        expected = -torch.bmm(metric, acceleration.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(force, expected, rtol=0, atol=0)
        torch.testing.assert_close(metric, torch.diag_embed(metric.diagonal(dim1=1, dim2=2)))


@pytest.mark.parametrize("captured", [False, True])
def test_spring_force_matches_dense_product_with_toggles(captured: bool) -> None:
    term = SpringAttractor({"mass": 1.3, "stiffness": 700.0, "damping": 40.0}, "cpu", captured)
    q = torch.tensor([[0.1, -0.4], [0.5, 0.7]])
    qd = torch.tensor([[-0.2, 0.3], [0.6, -0.1]])
    target = -q
    for toggle in (1.0, 0.0, torch.tensor([[0.2, 0.6], [0.8, 1.0]])):
        term.set_param_value("toggle", toggle)
        metric, force = term(q, qd, target)
        expected_metric = (1.3 * torch.eye(2)).expand(2, 2, 2)
        weights = toggle.unsqueeze(2) if torch.is_tensor(toggle) else toggle
        torch.testing.assert_close(metric, weights * expected_metric, rtol=0, atol=0)
        acceleration = -700.0 * (q - target) - 40.0 * qd
        expected = -torch.bmm(metric, acceleration.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(force, expected, rtol=0, atol=0)
    metric, force = term(q, qd, None)
    assert not metric.count_nonzero() and not force.count_nonzero()


@pytest.mark.parametrize("forcing", [False, True])
def test_single_term_then_external_force_and_multiple_terms(forcing: bool) -> None:
    with (Path(get_params_path()) / "global_fabric_params.yaml").open() as stream:
        params = yaml.safe_load(stream)["fabric_params"]["joint_limit_repulsion"]
    container = TaskmapContainer("identity", IdentityMap("cpu"), graph_capturable=True)
    container.add_fabric("limit", JointLimitRepulsion(forcing, deepcopy(params), "cpu", True))
    reference = JointLimitRepulsion(forcing, deepcopy(params), "cpu", False)
    q = torch.tensor([[0.1, 0.6], [0.9, 0.001]])
    qd = torch.tensor([[-0.2, 0.4], [0.0, -0.3]])
    features = {"limit": None}
    for external in (None, torch.full_like(q, 0.2), None):
        metric, potential, geometric = container.eval_fabrics(q, qd, features, external)
        expected_metric, expected_force = reference(q, qd, None)
        expected_potential = expected_force if forcing else torch.zeros_like(q)
        if external is not None:
            expected_potential = expected_potential + external
        torch.testing.assert_close(metric, expected_metric, rtol=0, atol=0)
        torch.testing.assert_close(potential, expected_potential, rtol=0, atol=0)
        torch.testing.assert_close(
            geometric, torch.zeros_like(q) if forcing else expected_force, rtol=0, atol=0
        )
    spring_params = {"mass": 1.3, "stiffness": 700.0, "damping": 40.0}
    container.add_fabric("spring", SpringAttractor(spring_params.copy(), "cpu", True))
    features["spring"] = -q
    spring = SpringAttractor(spring_params.copy(), "cpu", False)
    spring_metric, spring_force = spring(q, qd, -q)
    metric, potential, geometric = container.eval_fabrics(q, qd, features, None)
    torch.testing.assert_close(metric, expected_metric + spring_metric, rtol=0, atol=0)
    torch.testing.assert_close(potential, expected_potential + spring_force, rtol=0, atol=0)
    torch.testing.assert_close(
        geometric, torch.zeros_like(q) if forcing else expected_force, rtol=0, atol=0
    )
