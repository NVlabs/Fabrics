"""Body-part opt-outs prune both world spheres and incident self-collision pairs."""

import pytest
import torch

from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel


def make_fabric(options: dict[str, bool] | None = None, device: str = "cpu") -> GlobalFabric:
    return GlobalFabric(
        "rizon4s_sharpa.yaml",
        2,
        device,
        0.005,
        graph_capturable=False,
        cspace_only=True,
        include_collisions=False,
        collision_avoidance=options,
    )


@pytest.mark.parametrize(
    "options,spheres,pairs",
    [
        (None, 64, 437),
        ({"right_hand": False}, 17, 0),
        ({"right_arm": False}, 47, 0),
    ],
)
def test_disabled_parts_prune_world_points_and_self_pairs(options, spheres, pairs) -> None:
    fabric = make_fabric(options)
    assert fabric.num_joints == 29
    assert fabric.num_collision_spheres == spheres
    response = fabric.base_fabric_repulsion
    assert response.num_points == spheres
    assert response.allocated_data["num_self_pairs"] == pairs
    if pairs:
        offsets = response.allocated_data["self_partner_offsets"].numpy()
        partners = response.allocated_data["self_partner_indices"].numpy()
        assert len(offsets) == spheres + 1
        assert offsets[-1] == len(partners) == 2 * pairs
        assert partners.max() < spheres
    else:
        # Every Rizon-Sharpa self-collision pair joins the arm to the hand.
        assert response.allocated_data["self_partner_indices"] is None
    for name, enabled in (options or {}).items():
        if not enabled:
            assert fabric.get_sphere_indices_for_body_part(name) == []
    assert "joint_limit" in " ".join(fabric.taskmap_containers)


def evaluate(fabric: GlobalFabric) -> torch.Tensor:
    fabric.set_action_mode("cspace_pos")
    q = fabric.default_config.clone()
    qd = torch.zeros_like(q)
    targets = {p["name"] + "_cspace": q[:, p["joint_indices"]] for p in fabric.cspace_parts}
    targets["torque"] = torch.zeros_like(q)
    world = WorldMeshesModel(2, 1, fabric.device, world_filename=None)
    fabric.set_features(targets, q, qd, *world.get_object_ids())
    return fabric(q, qd, 0.005)


def test_explicit_enable_preserves_default_sphere_order_radii_and_dynamics() -> None:
    reference = make_fabric()
    enabled = make_fabric({name: True for name in reference.get_body_part_names()})
    assert enabled.collision_sphere_frames == reference.collision_sphere_frames
    assert enabled.get_sphere_radii() == reference.get_sphere_radii()
    for actual, expected in zip(evaluate(enabled), evaluate(reference), strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
        ),
    ],
)
def test_all_disabled_omits_collision_terms_and_can_evaluate(device: str) -> None:
    reference = make_fabric()
    fabric = make_fabric({name: False for name in reference.get_body_part_names()}, device)
    assert fabric.num_collision_spheres == 0
    assert "body_points" not in fabric.taskmap_containers
    assert fabric.base_fabric_repulsion is None
    status = fabric.collision_status
    assert status.shape == (2,)
    assert status.dtype == torch.bool
    assert status.device == fabric.default_config.device
    assert status.max().item() is False
    assert fabric.create_sphere_repulsion_weights().shape == (2, 0)
    for value in evaluate(fabric):
        assert torch.isfinite(value).all()
    assert fabric.collision_status is status
    assert not fabric.collision_status.any().item()
    positions, distances = fabric.get_collision_debug_state()
    assert positions.shape == distances.shape == (2, 0)


@pytest.mark.parametrize("options", [{"typo": False}, {"right_hand": 0}, {"right_hand": "false"}])
def test_invalid_part_options_fail_loud(options) -> None:
    with pytest.raises((TypeError, ValueError), match="collision_avoidance"):
        make_fabric(options)


def test_filtering_all_explicit_pairs_does_not_reenable_rule_pairs() -> None:
    reference = make_fabric()
    hand = reference.collision_sphere_frames[
        reference.get_sphere_indices_for_body_part("right_hand")[0]
    ]
    arm = reference.collision_sphere_frames[
        reference.get_sphere_indices_for_body_part("right_arm")[0]
    ]
    # Every Rizon-Sharpa rule joins the arm to the hand, so only an arm-to-arm rule survives
    # disabling the hand and can show a wrong fallback to the rules.
    rules = {"check_link_pairs": [["link2", "link6"]]}

    def build(
        body_repulsion: dict[str, dict[str, list[list[str]]] | list[list[str]]],
    ) -> GlobalFabric:
        return GlobalFabric(
            "rizon4s_sharpa.yaml",
            2,
            "cpu",
            0.005,
            graph_capturable=False,
            cspace_only=True,
            include_collisions=False,
            collision_avoidance={"right_hand": False},
            fabric_param_overrides={"body_repulsion": body_repulsion},
        )

    rules_only = build({"collision_rules": rules})
    assert rules_only.base_fabric_repulsion.allocated_data["num_self_pairs"] == 4
    fabric = build({"collision_rules": rules, "collision_sphere_pairs": [[hand, arm]]})
    assert fabric.num_collision_spheres == 17
    assert fabric.base_fabric_repulsion.allocated_data["num_self_pairs"] == 0
    assert fabric.base_fabric_repulsion.allocated_data["self_partner_indices"] is None
