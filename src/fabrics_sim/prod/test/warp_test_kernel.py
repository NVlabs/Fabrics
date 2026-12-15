# Copyright (c) 2022 NVIDIA CORPORATION.  All rights reserved.
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

""" A simple warp test kernel to verify we can call kernels and their helper functions from separate
files.
"""

import warp as wp


@wp.func
def select_dim(x: wp.vec3):
    return x[0]


@wp.func
def out_dim():
    return 0


@wp.kernel
def use_func_kernel(
        x: wp.vec3,
        out: wp.array(dtype=float)):

    tid = wp.tid()
    if tid == out_dim():
        out[tid] = select_dim(x)

