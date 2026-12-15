# Copyright (c) 2022 NVIDIA CORPORATION.  All rights reserved.
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

import warp as wp

import fabrics_sim.prod.test.testing as testing
from fabrics_sim.prod.kinematics import *
from fabrics_sim.utils.path_utils import get_urdf_path

""" Unit tests for fabrics_sim/prod/kinematics.py
"""

class KinTestBase(testing.TorchCudaTest):
    @classmethod
    def setUpClass(self):
        super().setUpClass()

        self.device = "cuda"
        self.batch_size = 10

        home_config = [0.00, -1.3, 0.00, -2.87, 0.00, 2.00, 0.75, 0., 0.]
        self.home_q = torch.tensor(home_config)
        self.batch_q = wp.torch.from_torch(self.home_q.repeat([self.batch_size, 1]))
        self.batch_qd = wp.zeros_like(self.batch_q)
        batch_qd_torch = wp.torch.to_torch(self.batch_qd)
        batch_qd_torch += torch.randn(batch_qd_torch.shape, device=self.device)


class KinematicsBaseTest(KinTestBase):
    def setup_franka(self):
        self.urdf_path = get_urdf_path("franka", "franka.urdf")
        self.kinematics_base = KinematicsBase(self.urdf_path, self.batch_size, self.device, verbose=self.verbose)

    def setup_allegro(self):
        self.urdf_path = get_urdf_path("kuka_allegro", "allegro.urdf")
        self.kinematics_base = KinematicsBase(self.urdf_path, self.batch_size, self.device, verbose=self.verbose)

    def test_extract_link_paths(self):
        """ Test extracting the link paths used by the kernels which thread across links.
        
        This test is inspection only, no automation.
        """
        self.setup_franka()
        if self.verbose:
            print("link_paths:\n", self.kinematics_base.link_paths)
            print("links:")
            for i, name in enumerate(self.kinematics_base.link_names):
                print("{}) {}".format(i, name))

    def test_link2cspace(self):
        """ Validates the cspace2link map.
        
        This test is inspection only, no automation.
        """
        self.setup_allegro()
        if self.verbose:
            for i, (q, name) in enumerate(zip(self.kinematics_base.urdf_info.link2cspace, self.kinematics_base.link_names)):
                print("{}) q:{}, name:{}".format(i, q, name))
            print("link2cspace: {}".format(self.kinematics_base.urdf_info.link2cspace))
            print("link_names: {}".format(self.kinematics_base.link_names))
            print("cspace_names: {}".format(self.kinematics_base.urdf_info.cspace_names))
            print("len(link2cspace): {}".format(len(self.kinematics_base.urdf_info.link2cspace)))
            print("len(link_names): {}".format(len(self.kinematics_base.link_names)))
            print("len(cspace_names): {}".format(len(self.kinematics_base.urdf_info.cspace_names)))


class KinematicsTest(KinTestBase):
    @classmethod
    def setUpClass(self):
        super().setUpClass()

        self.urdf_path = get_urdf_path("franka", "franka.urdf")
        self.kinematics = Kinematics(self.urdf_path, self.batch_size)

    def get_link_index(self, link_name):
        return self.kinematics.get_link_index(link_name)

    def ensure_standard_and_threaded_fk_evals_match(self, link_index):
        self.kinematics.eval(batch_q=self.batch_q, thread_across_links=False)
        fk_copy = self.kinematics.batch_link_transforms_torch.clone()
        self.kinematics.eval(batch_q=self.batch_q, thread_across_links=True)

        calc_err = torch.linalg.norm(fk_copy - self.kinematics.batch_link_transforms_torch)
        if self.verbose:
            print("calc_err: {}".format(calc_err))
        self.assertEqual(calc_err, 0.)  # Should be exactly the same -- same computation.

    def check_fk_eval(self, link_index, eff_x_expected, delta=2e-5):
        if self.verbose:
            print("link_index: {}".format(link_index))
            print("eff_x_expected: {}".format(eff_x_expected))
        self.kinematics.eval(batch_q=self.batch_q, thread_across_links=True)
        batch_fk_x = self.kinematics.batch_link_transforms_torch[:,link_index,:3].squeeze()
        if self.verbose:
            print("batch_fk_x:\n{}".format(batch_fk_x))

        err = torch.linalg.norm(eff_x_expected.repeat(self.batch_size, 1) - batch_fk_x)
        if self.verbose:
            print("batch_fk_x_err: {}".format(err))
        if delta is not None:
            self.assertAlmostEqual(0., err, delta=delta)

    def test_fk_eval(self):
        self.check_fk_eval(
                link_index=self.get_link_index("right_gripper"),
                eff_x_expected=torch.tensor([2.6780e-01, -9.9634e-08,  4.2836e-01]))
        self.check_fk_eval(
                link_index=self.get_link_index("panda_link4"),
                eff_x_expected=torch.tensor([-2.8242e-01, 1.7138e-07, 4.9702e-01]))
        self.check_fk_eval(
                link_index=self.get_link_index("panda_leftfingertip"),
                eff_x_expected=torch.tensor([2.6922e-01, -1.0010e-07,  4.2527e-01]))
        self.check_fk_eval(
                link_index=self.get_link_index("panda_rightfingertip"),
                eff_x_expected=torch.tensor([2.6922e-01, -1.0010e-07,  4.2527e-01]))

    def test_standard_threaded_equivalence(self):
        self.ensure_standard_and_threaded_fk_evals_match(self.get_link_index("right_gripper"))
        self.ensure_standard_and_threaded_fk_evals_match(self.get_link_index("panda_link4"))
        self.ensure_standard_and_threaded_fk_evals_match(self.get_link_index("panda_leftfingertip"))
        self.ensure_standard_and_threaded_fk_evals_match(self.get_link_index("panda_rightfinger"))


class JacobianTest(testing.TorchCudaTest):
    @classmethod
    def setUpClass(self):
        super().setUpClass()
        torch.set_printoptions(edgeitems=1000, linewidth=500)

    """ Expects self.{q_torch,kinematics} members.
    """
    def get_link_index(self, link_name):
        return self.kinematics.get_link_index(link_name)

    def validate_link_position_jacobian(self, link_name, delta):
        """ Validates a computed link position Jacobian against a finite-differenced approximation.
        """
        link_index = self.get_link_index(link_name)
        if self.verbose:
            print("\nvalidating jacobian for link {} (link index {})".format(link_name, link_index))

        q_torch = self.q_torch
        batch_q = wp.from_torch(q_torch.unsqueeze(0))

        # Computation we're validating.
        self.kinematics.eval(batch_q, jacobians=True, thread_across_links=False)
        J = self.kinematics.batch_link_jacobians_torch[0,link_index,:,:].t()
        if self.verbose:
            print("J:\n{}".format(J))

        # Reference calculation by finite-differencing.
        J_fd = self.kinematics.fd_position_jacobian_torch(q_torch, link_index)
        if self.verbose:
            print("J_fd:\n{}".format(J_fd))

        num_entries = J.numel()
        err = torch.linalg.norm(J_fd - J) / num_entries
        if self.verbose:
            print("err: {}".format(err))
        if delta is not None:
            self.assertAlmostEqual(0., err, delta=delta)
        else:
            if self.verbose:
                print("Skipping automated check because delta is None")

    def check_jacobians_against_each_other(self, link_name):
        """ Validates the two primary jacobian computational paths against one another.

        The two paths are defined by whether we supply batch_qd. If we don't, we use the simpler
        forward kinematic link transforms kernel and need to compute the joint axes separately. If
        we do supply batch_qd, we use the kernel which additionally computes the velocities. That
        kernel calculates those joint axes internally so they aren't computed separately.
        """
        link_index = self.get_link_index(link_name)
        if self.verbose:
            print("\nvalidating jacobian for link {} (link index {})".format(link_name, link_index))

        q_torch = self.q_torch
        batch_q = wp.from_torch(q_torch.unsqueeze(0))
        batch_qd = wp.zeros_like(batch_q)

        # Computation we're validating.
        self.kinematics.eval(batch_q, batch_qd, jacobians=True)
        J = self.kinematics.batch_link_jacobians_torch[0,link_index,:,:].t()
        if self.verbose:
            print("J:\n{}".format(J))

        # Reference calculation which the above method validates against finite-differencing.
        self.kinematics.eval(batch_q, jacobians=True)
        J_ref = self.kinematics.batch_link_jacobians_torch[0,link_index,:,:].t()
        if self.verbose:
            print("J:\n{}".format(J))

        err = torch.linalg.norm(J_ref - J)
        if self.verbose:
            print("err: {}".format(err))
        self.assertEqual(0., err)  # The computations should be exactly the same.


class FrankaJacobianTest(JacobianTest):
    @classmethod
    def setUpClass(self):
        super().setUpClass()
        self.batch_size = 10  # Just has to be larger than d+1
        self.urdf_path = get_urdf_path("franka", "franka.urdf")
        self.kinematics = Kinematics(self.urdf_path, self.batch_size)

        self.q_torch = torch.tensor([0.00, -1.3, 0.00, -2.87, 0.00, 2.00, 0.75, 0., 0.], device="cuda")

    def test_position_jacobian(self):
        self.validate_link_position_jacobian("right_gripper", delta=.0002)
        self.validate_link_position_jacobian("panda_link4", delta=.00005)
        self.validate_link_position_jacobian("panda_leftfingertip", delta=.0002)

    def test_jacobian_dependency(self):
        """ Validates whether joint-link dependencies are being handled properly in the Jacobian
        calculation. E.g. the right gripper is a child of the panda_hand link, and is not affected
        by either of the two finger joints. That means the last two columns of the right_gripper
        Jacobian, corresponding to those two finger joints, should be zero.
        """
        self.validate_link_position_jacobian("right_gripper", delta=.0002)
        self.validate_link_position_jacobian("panda_leftfingertip", delta=.0002)

    def test_ancestory_matrix(self):
        """ Print out the ancestory matrix for manual inspection. This test is print only, no
        automation.
        """
        if self.verbose:
            torch.set_printoptions(edgeitems=1000, linewidth=500)
            print("link_paths:\n{}".format(self.kinematics.link_paths))
            print("link_ancestory_matrix:\n{}".format(wp.torch.to_torch(self.kinematics.link_ancestory_matrix)))


class AllegroJacobianTest(JacobianTest):
    @classmethod
    def setUpClass(self):
        super().setUpClass()

        self.batch_size = 20  # Just has to be larger than d+1
        self.urdf_path = get_urdf_path("kuka_allegro", "allegro.urdf")
        self.kinematics = Kinematics(self.urdf_path, self.batch_size)

        torch.manual_seed(101)
        self.q_torch = torch.randn(self.kinematics.cspace_dim)
        self.qd_torch = torch.randn(self.kinematics.cspace_dim)

    def test_jacobian_dependency(self):
        """ Validates whether joint-link dependencies are being handled properly in the Jacobian calculation.
        """
        for link_name in self.kinematics.link_names:
            self.validate_link_position_jacobian(link_name, delta=2e-5)

    def test_jacobians_against_each_other(self):
        self.check_jacobians_against_each_other("index_biotac_tip")
        self.check_jacobians_against_each_other("middle_biotac_tip")
        self.check_jacobians_against_each_other("ring_biotac_tip")
        self.check_jacobians_against_each_other("thumb_biotac_tip")

    def test_ancestory_matrix(self):
        if self.verbose:
            torch.set_printoptions(edgeitems=1000, linewidth=500)
            print("link_names:\n{}".format(self.kinematics.link_names))
            print("link_paths:\n{}".format(self.kinematics.link_paths))
            print("link_ancestory_matrix:\n{}".format(wp.torch.to_torch(self.kinematics.link_ancestory_matrix)))
            for i, (link_name, cspace_index) in enumerate(zip(self.kinematics.link_names, self.kinematics.urdf_info.link2cspace)):
                print("{}) link name: {}, cspace index: {}".format(i, link_name, cspace_index))

    def test_compare_threaded_vs_standard_evals(self):
        """ Finite differencing using threaded evals is producing Jacobians that are out of order.
        This test isolates the issue.
        """
        if self.verbose:
            print("cspace_dim: {}".format(self.kinematics.cspace_dim))
            print("num_links: {}".format(self.kinematics.num_links))
        batch_q = wp.torch.from_torch(self.q_torch.unsqueeze(0))

        self.kinematics.eval(batch_q, thread_across_links=False)
        X_standard = self.kinematics.batch_link_transforms_torch[0,:].clone().squeeze()
        if self.verbose:
            print("X_standard:\n{}".format(X_standard))

        self.kinematics.eval(batch_q, thread_across_links=True)
        X_threaded = self.kinematics.batch_link_transforms_torch[0,:].clone().squeeze()
        if self.verbose:
            print("X_threaded:\n{}".format(X_threaded))

        err = torch.linalg.norm(X_standard - X_threaded)
        if self.verbose:
            print("err: {}".format(err))
        self.assertEqual(0., err)  # The computations should be exactly the same.

    def test_compare_threaded_vs_standard_evals_with_velocities(self):
        if self.verbose:
            print("cspace_dim: {}".format(self.kinematics.cspace_dim))
            print("num_links: {}".format(self.kinematics.num_links))
        batch_q = wp.torch.from_torch(self.q_torch.unsqueeze(0))
        batch_qd = wp.torch.from_torch(self.qd_torch.unsqueeze(0))

        self.kinematics.eval(batch_q, batch_qd, thread_across_links=False)
        X_standard = self.kinematics.batch_link_transforms_torch[0,:].clone().squeeze()
        if self.verbose:
            print("X_standard:\n{}".format(X_standard))

        self.kinematics.eval(batch_q, batch_qd, thread_across_links=True)
        X_threaded = self.kinematics.batch_link_transforms_torch[0,:].clone().squeeze()
        if self.verbose:
            print("X_threaded:\n{}".format(X_threaded))

        err = torch.linalg.norm(X_standard - X_threaded)
        if self.verbose:
            print("err: {}".format(err))
        self.assertEqual(0., err)  # The computations should be exactly the same.


class AllegroFkTest(testing.TorchCudaTest):
    @classmethod
    def setUpClass(self):
        super().setUpClass()

        self.batch_size = 1
        self.urdf_path = get_urdf_path("kuka_allegro", "allegro.urdf")
        self.kinematics = Kinematics(self.urdf_path, self.batch_size)

        self.q_torch = torch.tensor([
            0.02, 0.51, .49, .47,
            0.02, 0.51, .49, .47,
            0.02, 0.51, .49, .47,
            1.33, .25, .05, 0.30], device="cuda")

    def test_compare_fk_variants_against_each_other(self):
        batch_q = wp.torch.from_torch(self.q_torch.unsqueeze(0))
        batch_qd = wp.zeros_like(batch_q)

        self.kinematics.eval(batch_q, batch_qd, thread_across_links=False)
        batch_fk_from_velocity_kernel = self.kinematics.batch_link_transforms_torch.clone()
        if self.verbose:
            print("batch_fk_from_velocity_kernel:\n{}".format(batch_fk_from_velocity_kernel))

        self.kinematics.eval(batch_q, thread_across_links=False)
        batch_fk_from_standard_kernel = self.kinematics.batch_link_transforms_torch.clone()
        if self.verbose:
            print("batch_fk_from_standard_kernel:\n{}".format(batch_fk_from_standard_kernel))

        err = torch.linalg.norm(batch_fk_from_velocity_kernel - batch_fk_from_standard_kernel)
        if self.verbose:
            print("err: {}".format(err))
        self.assertEqual(0., err)


class AllegroJacobianAutodiffTest(testing.TorchCudaTest):
    def validate_autodiff_fk(self, use_velocity_kernel, thread_across_links=False):
        torch.set_printoptions(linewidth=10000)

        batch_size = 1
        urdf_path = get_urdf_path("kuka_allegro", "allegro.urdf")
        kinematics = Kinematics(urdf_path, batch_size)

        torch.manual_seed(101)
        batch_q_torch = torch.randn(batch_size, 16, device="cuda", requires_grad=True)
        batch_q = wp.torch.from_torch(batch_q_torch)
        batch_qd = None
        if use_velocity_kernel:
            batch_qd = wp.zeros_like(batch_q)
        if self.verbose:
            print("batch_q.requires_grad: {}".format(batch_q.requires_grad))
            if use_velocity_kernel:
                print("batch_qd.requires_grad: {}".format(batch_q.requires_grad))

        tape = wp.Tape()
        with tape:
            kinematics.eval(batch_q, batch_qd, jacobians=True, thread_across_links=thread_across_links)

        y = kinematics.batch_link_transforms
        link_index = kinematics.get_link_index("middle_biotac_tip")
        if self.verbose:
            print("link_index: {}".format(link_index))

        J_auto = torch.zeros(kinematics.batch_size, 3, kinematics.cspace_dim)
        e_torch = torch.zeros_like(kinematics.batch_link_transforms_torch)
        for output_dim in range(3):
            e_torch.zero_()
            e_torch[:, link_index, output_dim] = 1.
            e = wp.torch.from_torch(e_torch, dtype=wp.transform)
            if self.verbose:
                print("output_dim:{}, e:\n{}".format(output_dim, e))
            tape.backward(grads={y:e})

            grad = tape.gradients[batch_q]
            grad_torch = wp.torch.to_torch(grad)
            J_auto[:,output_dim,:] = grad_torch
            tape.zero()

        J_true = kinematics.batch_link_jacobians_torch[:,link_index,:,:].squeeze().t()

        if self.verbose:
            print("J_auto:\n{}".format(J_auto))
            print("J_true:\n{}".format(J_true))
            print("J_true.shape: {}".format(J_true.shape))

        err = torch.linalg.norm(J_auto - J_true)
        if self.verbose:
            print("err: {}".format(err))
        self.assertAlmostEqual(0., err, delta=1e-7)

    def test_autodiff_fk(self):
        self.validate_autodiff_fk(use_velocity_kernel=False)

    def test_autodiff_fk_vel(self):
        self.validate_autodiff_fk(use_velocity_kernel=True)

    def test_autodiff_jacobian_dot(self):
        self.validate_autodiff_jacobian_dot(use_velocity_kernel=False)
        self.validate_autodiff_jacobian_dot(use_velocity_kernel=True)

    def validate_autodiff_jacobian_dot(self, use_velocity_kernel):
        """ Test Jacobian autodiff by computing Jd.

        Autodiff: (d/dq J) qd, where the contraction is along the derivative dim.
        Numerical: Jd = 1/e (J(q + e qd) - J(q))
        """
        if self.verbose:
            print("======================================================")
            print("validating autodiff Jd. use_velocity_kernel: {}".format(use_velocity_kernel))
            print("======================================================")

        torch.set_printoptions(linewidth=10000)

        batch_size = 1
        urdf_path = get_urdf_path("kuka_allegro", "allegro.urdf")
        kinematics = Kinematics(urdf_path, batch_size, thread_across_links=False)

        torch.manual_seed(101)
        batch_q_torch = torch.randn(kinematics.batch_size, kinematics.cspace_dim,
                requires_grad=False)
        batch_q = wp.torch.from_torch(batch_q_torch)
        batch_qd_torch = torch.randn_like(batch_q_torch)
        batch_qd = wp.torch.from_torch(batch_qd_torch)

        batch_qd_in = None
        if use_velocity_kernel:
            batch_qd_in = batch_qd

        link_index = kinematics.get_link_index("middle_biotac_tip")

        # Calc numerical Jd for reference.
        kinematics.eval(batch_q, batch_qd_in, jacobians=True)
        J = kinematics.batch_link_jacobians_torch[:,link_index,:,:].squeeze().t().clone()

        eps = 1e-3
        batch_q_up = wp.torch.from_torch(batch_q_torch + eps * batch_qd_torch)
        kinematics.eval(batch_q_up, batch_qd_in, jacobians=True)
        J_up = kinematics.batch_link_jacobians_torch[:,link_index,:,:].clone().squeeze().t().clone()

        Jd_numerical = (J_up - J) / eps
        if self.verbose:
            print("Jd_numerical:\n{}".format(Jd_numerical))
            print("|Jd_numerical|: {}".format(torch.linalg.norm(Jd_numerical)))

            print("batch_q.requires_grad: {}".format(batch_q.requires_grad))
            print("batch_qd.requires_grad: {}".format(batch_qd.requires_grad))

        batch_q.requires_grad = True
        tape = wp.Tape()
        with tape:
            kinematics.eval(batch_q, batch_qd_in, jacobians=True, thread_across_links=False)

        if self.verbose:
            # TODO: save this off in the warp api unit tests
            print("recorded kernels")
            for i, launch in enumerate(tape.launches):
                kernel = launch[0]
                print("{}) kernel name: {}".format(i, kernel.key))

        dJ_auto = torch.zeros(kinematics.batch_size, 3, kinematics.cspace_dim, kinematics.cspace_dim)
        e_torch = torch.zeros_like(kinematics.batch_link_jacobians_torch)
        for i in range(3):
            for j in range(kinematics.cspace_dim):
                e_torch.zero_()
                e_torch[:, link_index, j, i] = 1.
                e = wp.torch.from_torch(e_torch, dtype=wp.vec3)
                tape.backward(grads={kinematics.batch_link_jacobians:e})

                grad = tape.gradients[batch_q]
                grad_torch = wp.torch.to_torch(grad)
                dJ_auto[:,i,j,:] = grad_torch
                tape.zero()

        dJ_auto = dJ_auto.squeeze()
        batch_qd_torch = batch_qd_torch.squeeze()
        if self.verbose:
            print("dJ_auto.shape: {}".format(dJ_auto.shape))
            print("batch_qd_torch.shape: {}".format(batch_qd_torch.shape))
        Jd_auto = dJ_auto.matmul(batch_qd_torch)
        if self.verbose:
            print("Jd_auto:\n{}".format(Jd_auto))

        err = torch.linalg.norm(Jd_auto - Jd_numerical)
        if self.verbose:
            print("|Jd_auto - Jd_numerical|: {}".format(err))
        self.assertAlmostEqual(0., err, delta=2e-4)

        # The following block validates that the same tape is correctly computing derivatives of x to get J.
        compute_J_auto = False
        if compute_J_auto:
            J_auto = torch.zeros(kinematics.batch_size, 3, kinematics.cspace_dim)
            e_torch = torch.zeros_like(kinematics.batch_link_transforms_torch)
            for i in range(3):
                e_torch.zero_()
                e_torch[:, link_index, i] = 1.
                e = wp.torch.from_torch(e_torch, dtype=wp.transform)
                tape.backward(grads={kinematics.batch_link_transforms:e})

                grad_torch = wp.torch.to_torch(tape.gradients[batch_q])
                J_auto[:,i,:] = grad_torch
                tape.zero()

            print("J_auto:\n{}".format(J_auto))

            J = kinematics.batch_link_jacobians_torch[:,link_index,:,:].squeeze().t()
            print("J:\n{}".format(J))


if __name__ == "__main__":
    testing.setup_testing_framework("kinematics_test", init_warp=True, clear_warp_cache=False)
    testing.run_tests()
