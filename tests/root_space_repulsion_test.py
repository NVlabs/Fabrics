"""Root collision pullbacks preserve sphere budgets without per-sphere joint metrics."""

from types import SimpleNamespace

import pytest
import torch

from fabrics_sim.fabric_terms.body_sphere_3d_repulsion import RootSpaceBodySphereRepulsion


def make_case(
    capturable: bool, forcing: bool, *, spheres: int = 17, joints: int = 11
) -> tuple[
    RootSpaceBodySphereRepulsion,
    torch.Tensor,
    torch.Tensor,
    dict[str, SimpleNamespace | torch.Tensor],
    torch.Tensor,
]:
    generator = torch.Generator().manual_seed(42)
    batch = 2
    blocks = torch.randn(batch, spheres, 3, 3, generator=generator)
    blocks = blocks @ blocks.transpose(-1, -2)
    blocks[:, 0] = 0  # a sphere with no active collision contribution
    repulsion = SimpleNamespace(
        base_metric=blocks,
        weighted_signed_distance=torch.linspace(-0.1, 0.8, batch * spheres).reshape(batch, spheres),
        accel_dir=torch.randn(batch, spheres, 3, generator=generator),
        collision_point_velocity=torch.randn(batch, spheres, 3, generator=generator),
    )
    params = dict(
        rescaled_min_dist=0.02,
        forcing_metric_scalar=0.2,
        forcing_metric_budget=3.0,
        geom_metric_scalar=0.1,
        geom_metric_budget=2.0,
        constant_accel=1.3,
        constant_accel_geom=2.1,
        damping_gain=0.5,
    )
    radii = torch.linspace(0.01, 0.1, spheres)
    term = RootSpaceBodySphereRepulsion(
        forcing, params, batch, joints, spheres, radii, "cpu", capturable
    )
    jac = torch.randn(batch, 3 * spheres, joints, generator=generator)
    q = torch.randn(batch, joints, generator=generator)
    qd = torch.randn(batch, joints, generator=generator)
    return term, q, qd, {"base_repulsion": repulsion, "jac": jac}, radii


@pytest.mark.parametrize("capturable", (False, True))
@pytest.mark.parametrize("forcing", (False, True))
def test_root_pullback_matches_independent_per_sphere_reference(
    capturable: bool, forcing: bool
) -> None:
    term, q, qd, features, radii = make_case(capturable, forcing)
    repulsion, jac = features["base_repulsion"], features["jac"]
    params = term.params
    normalized = (
        repulsion.base_metric
        / (repulsion.base_metric.square().sum(dim=(-2, -1)) + 1e-12).sqrt()[..., None, None]
    )
    weights = radii / radii.norm()
    scales = {}
    for name in ("forcing", "geom"):
        weight = (
            params[name + "_metric_scalar"]
            * weights
            / (
                repulsion.weighted_signed_distance.clamp(min=params["rescaled_min_dist"]).square()
                + 1e-6
            )
        )
        total = weight.sum(dim=-1, keepdim=True)
        scales[name] = total.clamp(max=params[name + "_metric_budget"]) * weight / (total + 1e-6)
    expected_metric = torch.zeros(q.shape[0], q.shape[1], q.shape[1])
    expected_force = torch.zeros_like(q)
    for sphere in range(radii.numel()):
        j = jac[:, 3 * sphere : 3 * (sphere + 1)]
        m = normalized[:, sphere]
        if forcing:
            metric = m * (scales["forcing"][:, sphere] + scales["geom"][:, sphere])[:, None, None]
            expected_metric += j.transpose(1, 2) @ metric @ j
        velocity = (j @ qd.unsqueeze(-1)).squeeze(-1) - repulsion.collision_point_velocity[
            :, sphere
        ]
        if forcing:
            acceleration = (
                -params["constant_accel"] * repulsion.accel_dir[:, sphere]
                - params["damping_gain"] * velocity
            )
            own_scale = scales["forcing"][:, sphere]
        else:
            acceleration = (
                -params["constant_accel_geom"]
                * repulsion.accel_dir[:, sphere]
                * velocity.square().sum(-1, keepdim=True)
            )
            own_scale = scales["geom"][:, sphere]
        expected_force -= (
            j.transpose(1, 2) @ (m * own_scale[:, None, None]) @ acceleration.unsqueeze(-1)
        ).squeeze(-1)
    metric, force = term(q, qd, features)
    torch.testing.assert_close(metric, expected_metric, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(force, expected_force, rtol=2e-5, atol=2e-5)
    metric_pointer = metric.data_ptr()
    term(q, qd, features)
    if capturable:
        assert term.metric.data_ptr() == metric_pointer


def test_large_collision_pullback_does_not_allocate_a_joint_metric_per_sphere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    term, q, qd, features, _ = make_case(True, True, spheres=148, joints=75)
    original_bmm = torch.bmm
    # Bound intermediates by a weighted Jacobian plus the single root metric.
    # The old 4096-env path needed 12.7 GiB for this bmm output alone.
    max_elements = 2 * max(features["jac"].numel(), q.shape[0] * q.shape[1] ** 2)

    def bounded_bmm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        output_elements = left.shape[0] * left.shape[1] * right.shape[2]
        assert output_elements <= max_elements, "per-sphere joint metric exceeds memory budget"
        return original_bmm(left, right)

    monkeypatch.setattr(torch, "bmm", bounded_bmm)
    term.metric_eval(q, qd, features)
