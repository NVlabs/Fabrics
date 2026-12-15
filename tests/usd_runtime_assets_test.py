"""USD controllers must not consult source URDFs or import urdfpy at startup."""

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import torch

from fabrics_sim.fabrics import fabric as fabric_module
from fabrics_sim.fabrics.global_fabric import GlobalFabric
from tests.controller_golden_utils import TIMESTEP, controller_trajectory
from tests.fabric_golden_utils import initialize_runtime

CONFIGS = sorted(
    path.name
    for path in (Path(__file__).parents[1] / "src/fabrics_sim/robot_configs").glob("*.yaml")
)


def test_usd_import_does_not_load_urdfpy() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import numpy as np; "
            "before = vars(np).get('float'); "
            "import fabrics_sim.fabrics.global_fabric; "
            "import fabrics_sim.worlds.world_mesh_model; "
            "assert 'urdfpy' not in sys.modules; "
            "assert vars(np).get('float') is before",
        ],
        check=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph runtime contract")
@pytest.mark.parametrize("config", CONFIGS)
def test_usd_controller_runs_without_urdf(config: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import newton

    def reject_urdf(*args, **kwargs):
        raise AssertionError("USD runtime must not resolve or import a URDF")

    monkeypatch.setattr(ET, "parse", reject_urdf)
    monkeypatch.setattr(fabric_module, "get_robot_urdf_path", reject_urdf)
    monkeypatch.setattr(newton.ModelBuilder, "add_urdf", reject_urdf)
    initialize_runtime("cuda:0")
    fabric = GlobalFabric(config, 1, "cuda:0", TIMESTEP, graph_capturable=True)
    assert Path(fabric.urdf_path).suffix == ".usd"
    for captured in (False, True):
        outputs = controller_trajectory(fabric, captured=captured)
        assert all(np.isfinite(value).all() for value in outputs.values())
