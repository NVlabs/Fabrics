# Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.
"""Unit tests for the `fabrics_sim` package version."""

# SRL
import fabrics_sim


def test_fabrics_sim_version() -> None:
    """Test `fabrics_sim` package version is set."""
    assert fabrics_sim.__version__ is not None
    assert fabrics_sim.__version__ != ""
