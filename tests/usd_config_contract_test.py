"""USD configuration order and variants reach every fabric consumer."""

from pathlib import Path

import pytest
import torch
import yaml

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.utils.utils import initialize_warp

CONFIG_DIR = Path(__file__).resolve().parents[1] / "src/fabrics_sim/robot_configs"


@pytest.mark.parametrize("cache_expansion", (False, True))
def test_public_reorder_preserves_mimic_expansion(cache_expansion: bool) -> None:
    initialize_warp("0")
    fabric = GlobalFabric("droid.yaml", 1, "cuda:0", 1 / 60, graph_capturable=False)
    original_names = fabric.get_joint_names().copy()
    q = torch.arange(1, 9, device="cuda:0", dtype=torch.float32).reshape(1, -1) / 100
    expected = {}
    values = dict(zip(original_names, q[0], strict=True))
    for name in fabric.full_joint_names:
        if name in fabric._mimic_info["mimics_raw"]:
            mimic = fabric._mimic_info["mimics_raw"][name]
            expected[name] = values[mimic["master"]] * mimic["multiplier"] + mimic["offset"]
        else:
            expected[name] = values[name]
    if cache_expansion:
        fabric.expand_q(q)

    reordered = [original_names[-1], *original_names[:-1]]
    fabric._apply_public_joint_order(reordered)
    q_reordered = torch.stack([values[name] for name in reordered]).reshape(1, -1)
    expanded = fabric.expand_q(q_reordered)
    torch.testing.assert_close(expanded[0], torch.stack(list(expected.values())), rtol=0, atol=0)
    info = fabric._mimic_info
    assert info["indep_joint_names"] == reordered
    assert [info["full_joint_names"][i] for i in info["indep_to_full"]] == reordered
    for full_idx, independent_idx in enumerate(info["full_to_indep"]):
        if independent_idx >= 0:
            assert info["full_joint_names"][full_idx] == reordered[independent_idx]


def test_point_to_line_constraint_uses_fabric_joint_set() -> None:
    initialize_warp("0")
    with (CONFIG_DIR / "kuka_allegro.yaml").open() as stream:
        config = yaml.safe_load(stream)["robot"]
    constraint = {
        "name": "palm_on_axis",
        "taskmap": {
            "type": "point_to_line",
            "point_frame": "r_palm_ctrl",
            "line_frame_a": "r_palm_ctrl_xp",
            "line_frame_b": "r_palm_ctrl_xn",
        },
        "attractor": {
            "type": "spring",
            "mass": 1.0,
            "stiffness": 1.0,
            "damping": 1.0,
            "target": [0.0, 0.0, 0.0],
        },
    }
    fabric = GlobalFabric(
        "kuka_allegro.yaml",
        1,
        "cuda:0",
        1 / 60,
        graph_capturable=False,
        robot_config_overrides={"constraints": [constraint]},
    )
    taskmap = fabric._build_constraint_taskmap(constraint["name"], constraint["taskmap"])
    q = torch.tensor([config["default_config_rad"]], device="cuda:0")
    x, jacobian = taskmap.forward_position(q, {})
    assert jacobian.shape == (1, 3, fabric.num_joints)
    assert torch.isfinite(jacobian).all()
    torch.testing.assert_close(x, torch.zeros_like(x), atol=1e-6, rtol=0)
