"""The exactness audit must not treat signed zeros or one-ULP changes as identical."""

import pytest
import torch

from tests.fabric_step_utils import OUTPUTS, assert_same_bits, assert_step_matches


@pytest.mark.parametrize("change", ("signed_zero", "one_ulp", "nonfinite"))
def test_bitwise_comparison_rejects_changed_or_nonfinite_values(change: str) -> None:
    expected = torch.tensor([0.0, 1.0, -2.0])
    actual = expected.clone()
    if change == "signed_zero":
        actual[0] = -0.0
        assert torch.equal(actual, expected)
    elif change == "one_ulp":
        actual[1] = torch.nextafter(actual[1], torch.tensor(float("inf")))
        torch.testing.assert_close(actual, expected)
    elif change == "nonfinite":
        actual[1] = expected[1] = float("inf")
    else:
        raise ValueError(change)
    with pytest.raises(AssertionError):
        assert_same_bits(actual, expected, change)


def test_bitwise_comparison_accepts_identical_noncontiguous_values() -> None:
    expected = torch.tensor([[0.0, -0.0], [1.0, -2.0]]).T
    assert_same_bits(expected.contiguous(), expected, "identical")


@pytest.mark.parametrize("field", OUTPUTS)
def test_step_comparison_rejects_output_corruption(field: str) -> None:
    expected = {
        "metric": torch.eye(3).unsqueeze(0),
        "metric_inv": torch.eye(3).unsqueeze(0),
        "force": torch.zeros(1, 3),
        "q_next": torch.zeros(1, 3),
        "qd_next": torch.zeros(1, 3),
        "qdd_next": torch.zeros(1, 3),
    }
    actual = {name: value.clone() for name, value in expected.items()}
    actual[field].flatten()[0] += 0.01
    with pytest.raises(AssertionError, match=field):
        assert_step_matches(actual, expected, "corrupted", bitwise=False)
