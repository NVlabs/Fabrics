"""An energy-free taskmap must not build or pull back dense zero buffers."""

import torch

from fabrics_sim.energy.euclidean_energy import EuclideanEnergy
from fabrics_sim.fabrics.taskmap_container import TaskmapContainer
from fabrics_sim.taskmaps.identity import IdentityMap


def test_empty_container_can_later_receive_an_energy() -> None:
    container = TaskmapContainer("identity", IdentityMap("cpu"), graph_capturable=True)
    q = torch.zeros(2, 3)
    qd = torch.ones_like(q)
    assert container.eval_energies(q, qd) == (None, None, None)
    assert container.M_energy_leaf is None
    container.add_energy("kinetic", EuclideanEnergy(2, 3, "cpu"))
    metric, force, energy = container.eval_energies(q, qd)
    torch.testing.assert_close(metric, torch.eye(3).expand(2, 3, 3))
    torch.testing.assert_close(force, torch.zeros_like(q))
    torch.testing.assert_close(energy, torch.full((2, 1), 1.5))
    second = EuclideanEnergy(2, 3, "cpu").scale(0.5)
    container.add_energy("second", second)
    metric, force, energy = container.eval_energies(q, qd)
    torch.testing.assert_close(metric, 1.5 * torch.eye(3).expand(2, 3, 3))
    torch.testing.assert_close(force, torch.zeros_like(q))
    torch.testing.assert_close(energy, torch.full((2, 1), 2.25))
