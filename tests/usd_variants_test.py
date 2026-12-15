"""Consumer overrides augment the common USD selections."""

import pytest

from fabrics_sim.utils.usd_variants import merge_usd_variants


@pytest.mark.parametrize("overrides", (None, {}, {"baseFixture": "fixed"}))
def test_shared_selections_survive_consumer_overrides(overrides: dict[str, str] | None) -> None:
    shared = {"handConfiguration": "no_left_hand", "collisionApproximation": "convexHull"}
    before = shared.copy()
    merged = merge_usd_variants(shared, overrides)
    assert merged.items() >= shared.items()
    assert shared == before
    assert merged is not shared


def test_explicit_consumer_choice_has_precedence() -> None:
    assert merge_usd_variants({"baseFixture": "floating"}, {"baseFixture": "fixed"}) == {
        "baseFixture": "fixed"
    }


@pytest.mark.parametrize("selections", ({"": "full"}, {"hands": ""}, {"hands": None}))
def test_empty_or_non_string_selection_is_rejected(selections: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="nonempty strings"):
        merge_usd_variants(selections)
