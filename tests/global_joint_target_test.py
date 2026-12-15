"""GlobalFabric validates the experimental discrete-energization option at construction."""

import pytest

from fabrics_sim.fabrics.global_fabric import GlobalFabric


@pytest.mark.parametrize("value,cspace_only", [(True, False), ("true", True)])
def test_discrete_energization_rejects_unsupported_configuration(value, cspace_only: bool) -> None:
    with pytest.raises(ValueError, match="discrete_energization"):
        GlobalFabric(
            "franka.yaml",
            1,
            "cpu",
            0.005,
            fabric_param_overrides={"discrete_energization": value},
            cspace_only=cspace_only,
        )
