# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.
"""Child process for initialize_warp_test.py; not collected by pytest.

Usage: python initialize_warp_child.py {warp_first|fabrics_first} <src dir>

Initialises Warp itself first when told to (as dextrah's fabric adapter finds it),
names two caches, then compiles and runs a kernel on the CPU. Prints one JSON line.
"""

import json
import os
import sys

import warp as wp

sys.path.insert(0, sys.argv[2])
from fabrics_sim.utils.utils import initialize_warp  # noqa: E402


@wp.kernel
def write_one(values: wp.array(dtype=float)):
    values[0] = 1.0


wp.config.log_level = wp.LOG_WARNING
order = sys.argv[1]
if order == "warp_first":
    wp.init()
elif order != "fabrics_first":
    raise SystemExit(f"unknown init order {order!r}")
initialize_warp("0")
first = wp.config.kernel_cache_dir
first_exists = os.path.isdir(first)
initialize_warp("fabric_steps_test")
second = wp.config.kernel_cache_dir

values = wp.zeros(1, dtype=float, device="cpu")
wp.launch(write_one, dim=1, inputs=[values], device="cpu")
print(
    json.dumps(
        {
            "first": first,
            "first_exists": first_exists,
            "second": second,
            "value": float(values.numpy()[0]),
        }
    )
)
