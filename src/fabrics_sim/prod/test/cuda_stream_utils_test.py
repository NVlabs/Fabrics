# Copyright (c) 2022 NVIDIA CORPORATION.  All rights reserved.
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

import warp as wp

import fabrics_sim.prod.cuda_stream_utils as cs_utils
import fabrics_sim.prod.test.testing as testing


class SetupTorchToUseWarpStreamsTest(testing.VerboseTest):
    def test_operates_only_once(self):
        if self.verbose:
            print("is_cuda_using_warp_streams: {}".format(cs_utils.is_cuda_using_warp_streams))
        self.assertFalse(cs_utils.is_cuda_using_warp_streams)
        cs_utils.setup_torch_to_use_warp_streams(verbose=self.verbose)
        self.assertTrue(cs_utils.is_cuda_using_warp_streams)

        if self.verbose:
            print("is_cuda_using_warp_streams: {}".format(cs_utils.is_cuda_using_warp_streams))
        cs_utils.setup_torch_to_use_warp_streams(verbose=self.verbose)
        self.assertTrue(cs_utils.is_cuda_using_warp_streams)

        if self.verbose:
            print("is_cuda_using_warp_streams: {}".format(cs_utils.is_cuda_using_warp_streams))
        cs_utils.setup_torch_to_use_warp_streams(verbose=self.verbose)
        self.assertTrue(cs_utils.is_cuda_using_warp_streams)

        if self.verbose:
            print("is_cuda_using_warp_streams: {}".format(cs_utils.is_cuda_using_warp_streams))


if __name__ == "__main__":
    testing.setup_testing_framework("cuda_stream_utils_test", init_warp=True, clear_warp_cache=False)
    testing.run_tests()
