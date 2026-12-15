"""Tests for Torch/Warp CUDA stream setup."""

import pytest

import fabrics_sim.prod.cuda_stream_utils as cuda_stream_utils


def test_stream_setup_is_a_noop_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cuda_stream_utils.torch.cuda, "device_count", lambda: 0)

    def fail_current_device() -> int:
        raise AssertionError("current_device must not be queried without CUDA")

    monkeypatch.setattr(cuda_stream_utils.torch.cuda, "current_device", fail_current_device)

    cuda_stream_utils.setup_torch_to_use_warp_streams(verbose=False)
