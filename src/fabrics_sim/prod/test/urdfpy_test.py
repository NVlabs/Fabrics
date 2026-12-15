# Copyright (c) 2022 NVIDIA CORPORATION.  All rights reserved.
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

""" Some simple tests to verify the urdfpy API.
"""

import urdfpy

import fabrics_sim.prod.test.testing as testing
from fabrics_sim.utils.path_utils import get_urdf_path


class UrdfpyTest(testing.VerboseTest):
    def test_load_urdf(self):
        """ A simple test of loading the URDF and printing some of its info.

        This test isn't automated because it's just for reference on the API.
        """
        if self.verbose:
            print("\n<<<running test>>>")
        urdf_path = get_urdf_path("franka", "franka.urdf")
        robot = urdfpy.URDF.load(urdf_path)

        for i, link in enumerate(robot.links):
            print("{}) {}".format(i, link.name))

        for i, joint in enumerate(robot.joints):
            print("{}) {} connects {} to {}".format(i, joint.name, joint.parent, joint.child))

        print("robot:\n", robot)
        print("base link: {}".format(robot.base_link.name))


if __name__ == "__main__":
    testing.setup_testing_framework("urdfpy_test")
    testing.run_tests()
