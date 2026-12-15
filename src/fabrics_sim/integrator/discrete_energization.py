"""Finite-step energization for a constant quadratic kinetic-energy metric."""

import torch


def discrete_geometric_acceleration(
    velocity: torch.Tensor,
    acceleration: torch.Tensor,
    energy_metric: torch.Tensor,
    timestep: float,
) -> torch.Tensor:
    """Apply a Cayley turn for constant quadratic kinetic energy.

    Continuous energization cancels instantaneous power, but explicit velocity
    integration adds a quadratic acceleration contribution to energy. Project
    residual power out, then integrate the tangent turn with the implicit
    midpoint (Cayley) formula in its two-dimensional velocity/acceleration plane.
    Unlike normalizing an Euler step, this permits turns beyond 90 degrees.

    For tangent acceleration a and E = v.T H v, the returned acceleration is
    (E*a - dt/2*(a.T H a)*v) / (E + dt**2/4*(a.T H a)). Forcing and damping
    must be added afterwards. This does not guarantee collision clearance.
    H must be constant positive semidefinite, and timestep must be positive.
    All operations support CUDA capture. If velocity and acceleration both lie
    in the energy nullspace, the original acceleration is retained.
    """
    metric_velocity = torch.bmm(energy_metric, velocity.unsqueeze(2)).squeeze(2)
    before = (velocity * metric_velocity).sum(1, keepdim=True)
    power = (acceleration * metric_velocity).sum(1, keepdim=True)
    tangent = acceleration - velocity * (power / before.clamp_min(1e-20))
    accel_energy = (tangent * torch.bmm(energy_metric, tangent.unsqueeze(2)).squeeze(2)).sum(
        1, keepdim=True
    )
    denominator = before + 0.25 * timestep * timestep * accel_energy
    corrected = (
        before * tangent - 0.5 * timestep * accel_energy * velocity
    ) / denominator.clamp_min(1e-20)
    return torch.where(denominator > 0.0, corrected, acceleration)
