"""A collision sphere radius can be driven at runtime without touching the other spheres."""

from collections.abc import Iterator

import pytest
import torch

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.utils.utils import initialize_warp
from tests.fabric_step_utils import FabricStepProbe, fabric_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA, no Isaac Sim")

DEVICE = "cuda:0"
BATCH_SIZE = 4
TIMESTEP = 1.0 / 60.0


@pytest.fixture
def fabric() -> Iterator[GlobalFabric]:
    initialize_warp("sphere_radius_runtime_test")
    yield GlobalFabric("franka.yaml", BATCH_SIZE, DEVICE, TIMESTEP)


def test_sphere_index_addresses_the_frame_list(fabric: GlobalFabric) -> None:
    frames = fabric.collision_sphere_frames
    assert [fabric.sphere_index(frame) for frame in frames] == list(range(len(frames)))
    with pytest.raises(ValueError):
        fabric.sphere_index("no_such_sphere_frame")


def test_radii_view_starts_at_the_configured_radii(fabric: GlobalFabric) -> None:
    radii_bn = fabric.sphere_radii_bn()
    assert radii_bn.shape == (BATCH_SIZE, fabric.num_collision_spheres)
    configured = torch.as_tensor(fabric.get_sphere_radii(), dtype=torch.float32, device=DEVICE)
    assert torch.equal(radii_bn, configured.expand(BATCH_SIZE, -1))


@pytest.mark.parametrize(
    "frame_position",
    [pytest.param(0, id="first"), pytest.param(-1, id="last")],
)
def test_set_sphere_radius_changes_only_that_sphere(
    fabric: GlobalFabric, frame_position: int
) -> None:
    index = fabric.sphere_index(fabric.collision_sphere_frames[frame_position])
    before_bn = fabric.sphere_radii_bn().clone()
    new_radius_m = 0.12

    fabric.set_sphere_radius(index, new_radius_m)

    after_bn = fabric.sphere_radii_bn()
    assert torch.equal(after_bn[:, index], torch.full((BATCH_SIZE,), new_radius_m, device=DEVICE))
    other_indices = [i for i in range(fabric.num_collision_spheres) if i != index]
    assert torch.equal(after_bn[:, other_indices], before_bn[:, other_indices])


def test_set_sphere_radius_rejects_per_env_radii(fabric: GlobalFabric) -> None:
    before_bn = fabric.sphere_radii_bn().clone()

    with pytest.raises(ValueError, match="one radius for every env"):
        fabric.set_sphere_radius(0, torch.linspace(0.05, 0.2, BATCH_SIZE, device=DEVICE))

    assert torch.equal(fabric.sphere_radii_bn(), before_bn)


@pytest.mark.parametrize("radius_m", [float("nan"), float("inf"), -0.01])
def test_set_sphere_radius_rejects_invalid_radii_without_changing_state(
    fabric: GlobalFabric, radius_m: float
) -> None:
    before_bn = fabric.sphere_radii_bn().clone()
    before = list(fabric.get_sphere_radii())
    weights = fabric.get_fabric_term("identity", "repulsion")._radius_weights.clone()

    with pytest.raises(ValueError, match="finite and non-negative"):
        fabric.set_sphere_radius(0, radius_m)
    with pytest.raises(IndexError):
        fabric.set_sphere_radius(fabric.num_collision_spheres, 0.1)

    assert torch.equal(fabric.sphere_radii_bn(), before_bn)
    assert fabric.get_sphere_radii() == before
    assert torch.equal(fabric.get_fabric_term("identity", "repulsion")._radius_weights, weights)


def test_get_sphere_radii_reports_the_radius_set_at_runtime(fabric: GlobalFabric) -> None:
    fabric.set_sphere_radius(0, 0.6)
    assert fabric.get_sphere_radii()[0] == 0.6
    assert float(fabric.sphere_radii_bn()[0, 0]) == pytest.approx(0.6)


def test_fabric_steps_finitely_with_every_sphere_disabled() -> None:
    initialize_warp("sphere_radius_runtime_test")
    with fabric_runtime(DEVICE):
        probe = FabricStepProbe("franka", DEVICE, graph_capturable=False)
        for index in range(probe.fabric.num_collision_spheres):
            probe.fabric.set_sphere_radius(index, 0.0)
        probe.load_inputs(probe.make_inputs(1))
        outputs = probe.eager()
    assert not probe.fabric.get_fabric_term("identity", "repulsion")._radius_weights.any()
    for name, value in outputs.items():
        assert torch.isfinite(value).all(), name


@pytest.mark.parametrize("term_name", ["repulsion", "geom_repulsion"])
def test_set_sphere_radius_refreshes_the_repulsion_budget_weights(
    fabric: GlobalFabric, term_name: str
) -> None:
    index = 0
    term = fabric.get_fabric_term("identity", term_name)
    fabric.set_sphere_radius(index, 0.0)
    assert term._radius_weights[index] == 0

    fabric.set_sphere_radius(index, 0.1)

    radii_n = fabric.sphere_radii_bn()[0]
    assert term._radius_weights[index] > 0
    torch.testing.assert_close(term._radius_weights, radii_n / radii_n.norm())
