# Copyright (c) 2022 NVIDIA CORPORATION.  All rights reserved.
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.


import argparse
import sys
import unittest

import warp as wp

from fabrics_sim.prod.cuda_stream_utils import set_default_torch_device_to_cuda


global args
global parser


def setup_testing_framework(name, init_warp=False, clear_warp_cache=True):
    """ Setup the testing framework.

    Does boiler plate initialization.
    - adds --verbose flag
    - initializes warp if specified
    - clears the warp cache if specified (only if init_warp is True).


    Arguments:
        name: The name of this testing module.
        init_warp: If True, call wp.init()
        clear_warp_cache: If init_warp is True and this is True, the warp cache is cleared. This
            defaults to True because often a test module pulls in helper warp functions and tests
            them in local kernels. This kernels aren't rebuilt if the warp function from the module
            changes, so we need to clear the cache to make sure everything of this module is
            rebuilt.
    """
    global parser
    parser = argparse.ArgumentParser(name)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help=("Turns on the verbose flag in any given test."),
    )

    if init_warp:
        wp.init()

        if clear_warp_cache:
            wp.build.clear_kernel_cache()  # Ensure kernels here that use helpers are built from scratch.


def run_tests():
    global parser
    global args
    args, unrecognized_args = parser.parse_known_args()
    test_framework_args = [sys.argv[0]] + unrecognized_args
    unittest.main(argv=test_framework_args)


class VerboseTest(unittest.TestCase):
    @classmethod
    def setUpClass(self):
        self.verbose = args.verbose


class TorchCudaTest(VerboseTest):
    @classmethod
    def setUpClass(self):
        super().setUpClass()
        set_default_torch_device_to_cuda(verbose=self.verbose)

