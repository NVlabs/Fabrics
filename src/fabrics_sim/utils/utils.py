# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.                          
                                                                                                     
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Implements several utility functions.
"""

import os

import torch
import warp as wp

# The kernel cache Warp resolved when it was initialised. It is kept from the first
# call because initialize_warp then points warp.config.kernel_cache_dir at a
# subdirectory of it, which a later call must not nest under.
_warp_kernel_cache_root: str | None = None


def initialize_warp(warp_cache_name: str) -> None:
    """Initialise Warp and compile into a named subdirectory of its kernel cache.

    Separate names keep the processes of a multi-GPU run from compiling into one
    directory. The subdirectory `warpcache_<warp_cache_name>` lies under the cache
    Warp resolves itself (`WARP_CACHE_PATH`, else the user cache directory, under the
    Warp version), so whatever moves or clears Warp's cache reaches it too. Calls may
    repeat with other names; each points the cache at that name under the root the
    first call found, so a cache root changed after the first call is not followed.
    See https://nvidia.github.io/warp/stable/api_reference/_generated/warp.config.kernel_cache_dir.html

    Args:
        warp_cache_name: Name of the subdirectory for generated code and compiled modules.
    """
    global _warp_kernel_cache_root

    wp.init()
    if _warp_kernel_cache_root is None:
        _warp_kernel_cache_root = wp.config.kernel_cache_dir
    wp.config.kernel_cache_dir = os.path.join(_warp_kernel_cache_root, "warpcache_" + warp_cache_name)
    # wp.init() creates only the cache it resolved; clear_kernel_cache() lists this one.
    os.makedirs(wp.config.kernel_cache_dir, exist_ok=True)

def capture_fabric(
    fabric, q, qd, qdd, timestep, fabric_integrator, inputs, device, *,
    capture_stream: torch.cuda.Stream | None = None,
):
    """
    Captures the fabric evaluation and integration into a CUDA graph for fast replay.

    Supports two calling conventions for `inputs`:
        1) Legacy (positional): a list/tuple that is unpacked as fabric.set_features(*inputs)
        2) Dict-based (UnifiedFabric): a dict with 'targets' and 'common_inputs' keys:
            {
                'targets': dict of body-part targets,
                'common_inputs': {
                    'batched_cspace_position': tensor,
                    'batched_cspace_velocity': tensor,
                    'object_ids': warp array,
                    'object_indicator': warp array,
                }
            }

    :param fabric: fabric instance (BaseFabric subclass)
    :param q: bxN tensor, joint positions
    :param qd: bxN tensor, joint velocities
    :param qdd: bxN tensor, joint accelerations
    :param timestep: float, simulation timestep
    :param fabric_integrator: integrator instance
    :param inputs: list/tuple (legacy) or dict (unified) of inputs for set_features
    :param device: str, CUDA device
    :param capture_stream: Optional caller-owned non-default stream. Omission creates
        an independent stream. Graphs captured on a shared stream can share BLAS
        workspace; callers must order their replays and other uses of that workspace.
    :return: (graph, q_new, qd_new, qdd_new)
    """
    # Determine calling convention
    if isinstance(inputs, dict) and 'targets' in inputs:
        def call_set_features():
            fabric.set_features(inputs['targets'], **inputs['common_inputs'])
    else:
        def call_set_features():
            fabric.set_features(*inputs)

    def tick():
        call_set_features()
        return fabric_integrator.step(q.detach(), qd.detach(), qdd.detach(), timestep)

    g, (q_new, qd_new, qdd_new) = capture_callable(tick, device, capture_stream=capture_stream)
    return (g, q_new, qd_new, qdd_new)


def capture_callable(fn, device, *, capture_stream: torch.cuda.Stream | None = None, warmup: int = 3):
    """Record `fn()` — a fixed sequence of torch / warp device work on preallocated buffers — into a CUDA graph.

    `fn` is run `warmup` times eagerly on the capture stream (lazy allocations, kernel loads), then once more under capture.
    Torch and warp share the capture stream, so warp kernels launched by `fn` are recorded too. The caller feeds later replays by
    copying into the tensors `fn` reads and reads results from the tensors the captured call returned (static addresses).
    Warm-up runs mutate whatever state `fn` touches; restore it before the first live replay if that matters.

    :param capture_stream: Optional caller-owned non-default stream (see capture_fabric).
    :return: (graph, result of the captured call)
    """
    caller_stream = torch.cuda.current_stream(device)
    torch_stream = (
        torch.cuda.Stream(device=caller_stream.device) if capture_stream is None else capture_stream
    )
    if torch_stream.device != caller_stream.device:
        raise ValueError(
            f"Capture stream belongs to {torch_stream.device}, expected {caller_stream.device}"
        )
    if torch_stream.cuda_stream == 0:
        raise ValueError("Capture stream must be non-default")
    # Warmup consumes tensors produced before this call, including on non-default streams.
    torch_stream.wait_stream(caller_stream)
    warp_stream = wp.stream_from_torch(torch_stream)
    try:
        # Restore both producers with device-side dependencies before owners can release buffers.
        with torch.cuda.stream(torch_stream), wp.ScopedStream(warp_stream, sync_exit=True):
            for _ in range(warmup):
                fn()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch_stream):
                result = fn()
    finally:
        caller_stream.wait_stream(torch_stream)
    return g, result

# TODO: need to test this. v should be a function of u
def jvp(v, u, w, retain_graph=False, create_graph=False):
    """
    Calculates batched Jacobian-vector product, \partial_u v * w.
    -----------------------------
    @param v: batched vector with shape (b, n), b is batch size
    @param u: batched vector with shape (b, m)
    @param w: batched vector with shape (b, m)
    @return jvp_result: batched vector with shape (b, n)
    """
    
    assert torch.is_tensor(v) and torch.is_tensor(u) and torch.is_tensor(w)
    u.grad = torch.zeros(u.shape, requires_grad=True, device='cuda') 
    v.backward(torch.ones(v.shape, device='cuda'), retain_graph=retain_graph, create_graph=create_graph)
    jvp_result = torch.clone(u.grad)

    return jvp_result

def jacobian(v, u, retain_graph=True, create_graph=True):
    """
    Calculates batched Jacobian, \partial_u v
    -----------------------------
    @param v: batched vector with shape (b, n), b is batch size
    @param u: batched vector with shape (b, m)
    @return jacobian: batched tensor with shape (b, n, m)
    """

    # Calculate another jacobian which becomes the root mass
    jacobian = torch.zeros(v.shape[0], v.shape[1], u.shape[1], device='cuda')
    g_vec = torch.zeros(v.shape, device='cuda')

    #jacobian_per_leaf_coordinate = []

    if u.grad is not None:
        with torch.no_grad():
            u.grad *= 0.
    u.grad = torch.zeros(u.shape, requires_grad=True, device='cuda') 
    for i in range(v.shape[1]):
        g_vec *= 0.
        g_vec[:, i] = 1.0
        v.backward(g_vec, retain_graph=retain_graph, create_graph=create_graph)
        jacobian[:,i,:] = torch.clone(u.grad).detach()
        #jacobian_per_leaf_coordinate.append(torch.clone(u.grad))
        with torch.no_grad():
            u.grad *= 0.

    #jacobian = torch.stack(jacobian_per_leaf_coordinate, 1)

    return jacobian
            
#start = torch.cuda.Event(enable_timing=True)
#end = torch.cuda.Event(enable_timing=True)
#start.record()
## do stuff
#end.record()
#torch.cuda.synchronize()
#print('timey map', start.elapsed_time(end), 'name', container.name)
