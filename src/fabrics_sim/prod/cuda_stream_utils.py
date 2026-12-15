# Copyright (c) 2022 NVIDIA CORPORATION.  All rights reserved.
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Cuda stream utils.

Includes:
- Enabling torch to use warp's custom stream so we don't need to synchronize between them.
- Setting default device for torch.
- Standard setup util that sets them up in a canonical way.

Utils here default to being verbose so it's clear that these global changes are being made.
"""

import torch
import warp as wp

# Devices already set to use warp streams (per-device, not a single
# global flag: a process may legitimately configure a second device later).
_warp_stream_devices = set()

# Back-compat alias for external readers of the old global flag.
is_cuda_using_warp_streams = False


def setup_torch_to_use_warp_streams(verbose=True, devices=None):
    """Set torch to use the custom streams warp uses.

    Setting up torch this way ensures that torch kernels are run on the same (custom) stream warp
    uses. That means torch kernels and warp kernels can be called one after the other and they'll
    automatically pack onto the same stream without requiring synchronization.

    devices: iterable of CUDA device indices to configure. Default None =
    the CURRENT device only. This must NOT default to all visible GPUs:
    entering torch.cuda.device(i) creates a CUDA context on device i, and
    on a busy multi-job server creating contexts on saturated sibling GPUs
    OOMs — killing a worker whose own GPU is fine (dex-scale worker-
    recycling failures, 2026-08-24). Pass an explicit list only when the
    process genuinely runs fabrics on several devices.
    """
    global is_cuda_using_warp_streams
    if devices is None:
        cuda_device_count = torch.cuda.device_count()
        if cuda_device_count == 0:
            if verbose:
                print("<<< no CUDA devices; torch/warp stream setup skipped >>>")
            return
        current = torch.cuda.current_device()
        # Loud misconfiguration guard: under a rank launcher (torchrun /
        # dex-scale workers exporting LOCAL_RANK), the current device
        # should match the rank's device by the time fabrics sets up.
        # current==0 with LOCAL_RANK!=0 almost always means the caller
        # forgot torch.cuda.set_device before env/fabrics construction —
        # every worker would silently pile its streams (and contexts)
        # onto cuda:0 (the dex-scale fleet bug, 2026-08-24).
        import os

        local_rank = os.environ.get("LOCAL_RANK")
        if local_rank is not None and cuda_device_count > 1 and int(local_rank) != current:
            print(
                f"<<< WARNING: warp-stream setup on cuda:{current} but "
                f"LOCAL_RANK={local_rank} — did the caller forget "
                f"torch.cuda.set_device() before fabrics construction? "
                f"Configuring cuda:{current} anyway. >>>",
                flush=True,
            )
        devices = [current]
    todo = [int(i) for i in devices if int(i) not in _warp_stream_devices]
    if not todo:
        if verbose:
            print("<<< torch is already set to use warp streams >>>")
        return

    if verbose:
        print(f"<<< setting torch to use warp streams (devices {todo}) >>>")

    # make Torch use the same (non-default) streams as Warp. The
    # wp.ScopedDevice pin is load-bearing: whether wp.get_cuda_device()
    # follows torch.cuda.device(i) is warp-version-dependent (warp may
    # resolve "current" off its own device stack rather than the CUDA
    # context torch made current), and without the pin each device could
    # be handed ANOTHER device's warp stream.
    for i in todo:
        with torch.cuda.device(i), wp.ScopedDevice(f"cuda:{i}"):
            cuda_stream = wp.get_cuda_device().stream
            torch.cuda.set_stream(torch.cuda.ExternalStream(cuda_stream.cuda_stream))
        _warp_stream_devices.add(i)
    is_cuda_using_warp_streams = True


def set_default_torch_device_to_cuda(verbose=True):
    if verbose:
        print("<<< setting torch default device to cuda (floats) >>>")

    torch.set_default_tensor_type("torch.cuda.FloatTensor")
