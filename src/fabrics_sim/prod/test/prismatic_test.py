# Copyright (c) 2022 NVIDIA CORPORATION.  All rights reserved.
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

from pathlib import Path

import torch
import warp as wp

import fabrics_sim.prod.test.testing as testing
from fabrics_sim.prod.kinematics import Kinematics, KinematicsBase
from fabrics_sim.utils.path_utils import get_urdf_path


class PrismaticKinematicsTest(testing.TorchCudaTest):
    """Tests for prismatic joint support in the kinematics pipeline.

    Uses a test URDF with interleaved prismatic and revolute joints:
        base -> link1 (prismatic X) -> link2 (prismatic Y) -> link3 (revolute Z)
             -> link4 (prismatic Z) -> link5 (revolute Z) -> ee_link (fixed)
    """
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.device = "cuda"
        cls.batch_size = 10

        cls.urdf_path = str(Path(__file__).with_name("test_prismatic.urdf"))
        cls.kinematics = Kinematics(cls.urdf_path, cls.batch_size)

        # Verify we have the expected structure: 3 prismatic + 2 revolute = 5 cspace dims
        assert cls.kinematics.cspace_dim == 5, \
            f"Expected 5 cspace dims, got {cls.kinematics.cspace_dim}"

    def test_cspace_mapping(self):
        """Verify prismatic joints are mapped into cspace alongside revolute."""
        info = self.kinematics.urdf_info
        if self.verbose:
            print("cspace_names:", info.cspace_names)
            print("cspace_dim:", self.kinematics.cspace_dim)
            for i, (name, cs) in enumerate(zip(self.kinematics.link_names, info.link2cspace)):
                print(f"  link {i}: {name}, cspace_index={cs}")

        self.assertEqual(self.kinematics.cspace_dim, 5)
        self.assertIn("joint_px", info.cspace_names)
        self.assertIn("joint_py", info.cspace_names)
        self.assertIn("joint_pz", info.cspace_names)
        self.assertIn("joint_rz", info.cspace_names)
        self.assertIn("joint_rz2", info.cspace_names)

    def test_fk_prismatic_translation(self):
        """Verify that prismatic joints produce pure translations."""
        q_torch = torch.zeros(self.batch_size, 5, device=self.device)
        # Set prismatic X to 1.0
        px_idx = self.kinematics.urdf_info.cspace_name2index_map["joint_px"]
        q_torch[:, px_idx] = 1.0

        batch_q = wp.torch.from_torch(q_torch)
        self.kinematics.eval(batch_q, thread_across_links=False)

        # link1 should be translated by 1.0 along X relative to base
        link1_idx = self.kinematics.get_link_index("link1")
        base_idx = self.kinematics.get_link_index("base_link")

        link1_pos = self.kinematics.batch_link_transforms_torch[0, link1_idx, :3]
        base_pos = self.kinematics.batch_link_transforms_torch[0, base_idx, :3]

        diff = link1_pos - base_pos
        if self.verbose:
            print(f"base_pos: {base_pos}")
            print(f"link1_pos: {link1_pos}")
            print(f"diff: {diff}")

        # X should be 1.0, Y and Z should be 0 (Z offset is from joint origin)
        self.assertAlmostEqual(diff[0].item(), 1.0, delta=1e-5)
        self.assertAlmostEqual(diff[1].item(), 0.0, delta=1e-5)

    def test_fk_prismatic_no_rotation(self):
        """Verify that prismatic joints don't change orientation."""
        q_torch = torch.zeros(self.batch_size, 5, device=self.device)
        # Move all prismatic joints
        px_idx = self.kinematics.urdf_info.cspace_name2index_map["joint_px"]
        py_idx = self.kinematics.urdf_info.cspace_name2index_map["joint_py"]
        pz_idx = self.kinematics.urdf_info.cspace_name2index_map["joint_pz"]
        q_torch[:, px_idx] = 2.0
        q_torch[:, py_idx] = -1.5
        q_torch[:, pz_idx] = 0.7

        batch_q = wp.torch.from_torch(q_torch)
        self.kinematics.eval(batch_q, thread_across_links=False)

        # link2 (after two prismatic joints and before revolute) should have identity rotation
        link2_idx = self.kinematics.get_link_index("link2")
        quat = self.kinematics.batch_link_transforms_torch[0, link2_idx, 3:7]
        # Quaternion should be identity (w=1, x=y=z=0) — warp stores as [x,y,z,w]
        if self.verbose:
            print(f"link2 quaternion: {quat}")
        self.assertAlmostEqual(quat[3].item(), 1.0, delta=1e-5)  # w
        self.assertAlmostEqual(quat[0].item(), 0.0, delta=1e-5)  # x
        self.assertAlmostEqual(quat[1].item(), 0.0, delta=1e-5)  # y
        self.assertAlmostEqual(quat[2].item(), 0.0, delta=1e-5)  # z

    def test_standard_vs_threaded_fk(self):
        """Verify standard and threaded FK give identical results with prismatic joints."""
        torch.manual_seed(42)
        q_torch = torch.randn(self.batch_size, 5, device=self.device)
        batch_q = wp.torch.from_torch(q_torch)

        self.kinematics.eval(batch_q, thread_across_links=False)
        fk_standard = self.kinematics.batch_link_transforms_torch.clone()

        self.kinematics.eval(batch_q, thread_across_links=True)
        fk_threaded = self.kinematics.batch_link_transforms_torch.clone()

        err = torch.linalg.norm(fk_standard - fk_threaded)
        if self.verbose:
            print(f"Standard vs threaded FK error: {err}")
        self.assertEqual(0., err)

    def test_velocity_kernel_fk_matches(self):
        """Verify FK from velocity kernel matches standard FK."""
        torch.manual_seed(42)
        q_torch = torch.randn(self.batch_size, 5, device=self.device)
        batch_q = wp.torch.from_torch(q_torch)
        batch_qd = wp.zeros_like(batch_q)

        self.kinematics.eval(batch_q, thread_across_links=False)
        fk_standard = self.kinematics.batch_link_transforms_torch.clone()

        self.kinematics.eval(batch_q, batch_qd, thread_across_links=False)
        fk_velocity = self.kinematics.batch_link_transforms_torch.clone()

        err = torch.linalg.norm(fk_standard - fk_velocity)
        if self.verbose:
            print(f"Standard vs velocity kernel FK error: {err}")
        self.assertEqual(0., err)

    def test_velocity_kernel_threaded_matches(self):
        """Verify threaded velocity kernel matches standard velocity kernel."""
        torch.manual_seed(42)
        q_torch = torch.randn(self.batch_size, 5, device=self.device)
        qd_torch = torch.randn(self.batch_size, 5, device=self.device)
        batch_q = wp.torch.from_torch(q_torch)
        batch_qd = wp.torch.from_torch(qd_torch)

        self.kinematics.eval(batch_q, batch_qd, thread_across_links=False)
        fk_standard = self.kinematics.batch_link_transforms_torch.clone()
        vel_standard = self.kinematics.batch_link_spatial_velocities_torch.clone()

        self.kinematics.eval(batch_q, batch_qd, thread_across_links=True)
        fk_threaded = self.kinematics.batch_link_transforms_torch.clone()
        vel_threaded = self.kinematics.batch_link_spatial_velocities_torch.clone()

        fk_err = torch.linalg.norm(fk_standard - fk_threaded)
        vel_err = torch.linalg.norm(vel_standard - vel_threaded)
        if self.verbose:
            print(f"FK error: {fk_err}, velocity error: {vel_err}")
        self.assertEqual(0., fk_err)
        self.assertEqual(0., vel_err)


class PrismaticJacobianTest(testing.TorchCudaTest):
    """Tests that validate position Jacobians against finite-differencing for mixed
    revolute+prismatic kinematic chains."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.device = "cuda"
        cls.batch_size = 10
        cls.urdf_path = str(Path(__file__).with_name("test_prismatic.urdf"))
        cls.kinematics = Kinematics(cls.urdf_path, cls.batch_size)

        torch.manual_seed(101)
        cls.q_torch = torch.randn(cls.kinematics.cspace_dim, device=cls.device)

    def validate_position_jacobian(self, link_name, delta=2e-5):
        """Validate computed Jacobian against finite-differenced Jacobian for a given link."""
        link_index = self.kinematics.get_link_index(link_name)
        batch_q = wp.from_torch(self.q_torch.unsqueeze(0))

        # Analytical Jacobian from kernel
        self.kinematics.eval(batch_q, jacobians=True, thread_across_links=False)
        J = self.kinematics.batch_link_jacobians_torch[0, link_index, :, :].t()

        # Finite-differenced Jacobian
        J_fd = self.kinematics.fd_position_jacobian_torch(self.q_torch, link_index)

        num_entries = J.numel()
        err = torch.linalg.norm(J_fd - J) / num_entries
        if self.verbose:
            print(f"\nLink: {link_name} (index {link_index})")
            print(f"J:\n{J}")
            print(f"J_fd:\n{J_fd}")
            print(f"err: {err}")
        self.assertAlmostEqual(0., err, delta=delta)

    def test_jacobian_all_links(self):
        """Validate Jacobians for every link in the prismatic test robot."""
        for link_name in self.kinematics.link_names:
            self.validate_position_jacobian(link_name, delta=2e-4)

    def test_jacobian_with_velocity_kernel(self):
        """Validate Jacobians computed via the velocity kernel path match the standard path."""
        batch_q = wp.from_torch(self.q_torch.unsqueeze(0))
        batch_qd = wp.zeros_like(batch_q)

        for link_name in self.kinematics.link_names:
            link_index = self.kinematics.get_link_index(link_name)

            # Standard path (FK + separate axes + jacobians)
            self.kinematics.eval(batch_q, jacobians=True, thread_across_links=False)
            J_standard = self.kinematics.batch_link_jacobians_torch[0, link_index, :, :].t().clone()

            # Velocity kernel path
            self.kinematics.eval(batch_q, batch_qd, jacobians=True, thread_across_links=False)
            J_velocity = self.kinematics.batch_link_jacobians_torch[0, link_index, :, :].t().clone()

            err = torch.linalg.norm(J_standard - J_velocity)
            if self.verbose:
                print(f"Link {link_name}: J_standard vs J_velocity error = {err}")
            self.assertEqual(0., err)

    def test_prismatic_jacobian_structure(self):
        """Verify that prismatic joint Jacobian columns are the joint axis direction,
        not a cross-product."""
        # At zero config, prismatic X joint axis is [1,0,0] in world frame.
        q_torch = torch.zeros(self.kinematics.cspace_dim, device=self.device)
        batch_q = wp.from_torch(q_torch.unsqueeze(0))

        self.kinematics.eval(batch_q, jacobians=True, thread_across_links=False)

        ee_idx = self.kinematics.get_link_index("ee_link")
        J = self.kinematics.batch_link_jacobians_torch[0, ee_idx, :, :].t()

        px_col = self.kinematics.get_cspace_index("joint_px")
        py_col = self.kinematics.get_cspace_index("joint_py")

        if self.verbose:
            print(f"Full ee_link Jacobian:\n{J}")
            print(f"Prismatic X column (idx {px_col}): {J[:, px_col]}")
            print(f"Prismatic Y column (idx {py_col}): {J[:, py_col]}")

        # At zero config, prismatic X should produce [1,0,0] Jacobian column
        self.assertAlmostEqual(J[0, px_col].item(), 1.0, delta=1e-5)
        self.assertAlmostEqual(J[1, px_col].item(), 0.0, delta=1e-5)
        self.assertAlmostEqual(J[2, px_col].item(), 0.0, delta=1e-5)

        # At zero config, prismatic Y should produce [0,1,0] Jacobian column
        self.assertAlmostEqual(J[0, py_col].item(), 0.0, delta=1e-5)
        self.assertAlmostEqual(J[1, py_col].item(), 1.0, delta=1e-5)
        self.assertAlmostEqual(J[2, py_col].item(), 0.0, delta=1e-5)


class PrismaticAutodiffTest(testing.TorchCudaTest):
    """Test autodiff through the FK pipeline with prismatic joints.

    Validates that warp tape backward produces correct gradients matching the
    analytical Jacobian for mixed revolute+prismatic chains.
    """

    def test_autodiff_fk_matches_jacobian(self):
        """Validate that autodiff of FK position matches the analytical Jacobian."""
        batch_size = 1
        urdf_path = str(Path(__file__).with_name("test_prismatic.urdf"))
        kinematics = Kinematics(urdf_path, batch_size, thread_across_links=False)

        torch.manual_seed(101)
        batch_q_torch = torch.randn(batch_size, kinematics.cspace_dim,
                                    device="cuda", requires_grad=True)
        batch_q = wp.torch.from_torch(batch_q_torch)

        tape = wp.Tape()
        with tape:
            kinematics.eval(batch_q, jacobians=True, thread_across_links=False)

        link_index = kinematics.get_link_index("ee_link")
        y = kinematics.batch_link_transforms

        J_auto = torch.zeros(batch_size, 3, kinematics.cspace_dim)
        e_torch = torch.zeros_like(kinematics.batch_link_transforms_torch)
        for output_dim in range(3):
            e_torch.zero_()
            e_torch[:, link_index, output_dim] = 1.
            e = wp.torch.from_torch(e_torch, dtype=wp.transform)
            tape.backward(grads={y: e})

            grad = tape.gradients[batch_q]
            grad_torch = wp.torch.to_torch(grad)
            J_auto[:, output_dim, :] = grad_torch
            tape.zero()

        J_true = kinematics.batch_link_jacobians_torch[:, link_index, :, :].squeeze().t()

        err = torch.linalg.norm(J_auto - J_true)
        if self.verbose:
            print(f"J_auto:\n{J_auto}")
            print(f"J_true:\n{J_true}")
            print(f"autodiff vs analytical Jacobian error: {err}")
        self.assertAlmostEqual(0., err, delta=1e-6)

    def test_autodiff_jacobian_dot(self):
        """Validate autodiff Jdot: (d/dq J) qd matches numerical finite difference."""
        batch_size = 1
        urdf_path = str(Path(__file__).with_name("test_prismatic.urdf"))
        kinematics = Kinematics(urdf_path, batch_size, thread_across_links=False)

        torch.manual_seed(101)
        batch_q_torch = torch.randn(batch_size, kinematics.cspace_dim, requires_grad=False)
        batch_q = wp.torch.from_torch(batch_q_torch)
        batch_qd_torch = torch.randn_like(batch_q_torch)

        link_index = kinematics.get_link_index("ee_link")

        # Numerical Jdot via finite differencing
        kinematics.eval(batch_q, jacobians=True)
        J = kinematics.batch_link_jacobians_torch[:, link_index, :, :].squeeze().t().clone()

        eps = 1e-3
        batch_q_up = wp.torch.from_torch(batch_q_torch + eps * batch_qd_torch)
        kinematics.eval(batch_q_up, jacobians=True)
        J_up = kinematics.batch_link_jacobians_torch[:, link_index, :, :].squeeze().t().clone()

        Jd_numerical = (J_up - J) / eps

        # Autodiff Jdot
        batch_q.requires_grad = True
        tape = wp.Tape()
        with tape:
            kinematics.eval(batch_q, jacobians=True, thread_across_links=False)

        dJ_auto = torch.zeros(batch_size, 3, kinematics.cspace_dim, kinematics.cspace_dim)
        e_torch = torch.zeros_like(kinematics.batch_link_jacobians_torch)
        for i in range(3):
            for j in range(kinematics.cspace_dim):
                e_torch.zero_()
                e_torch[:, link_index, j, i] = 1.
                e = wp.torch.from_torch(e_torch, dtype=wp.vec3)
                tape.backward(grads={kinematics.batch_link_jacobians: e})

                grad = tape.gradients[batch_q]
                grad_torch = wp.torch.to_torch(grad)
                dJ_auto[:, i, j, :] = grad_torch
                tape.zero()

        dJ_auto = dJ_auto.squeeze()
        batch_qd_torch = batch_qd_torch.squeeze()
        Jd_auto = dJ_auto.matmul(batch_qd_torch)

        err = torch.linalg.norm(Jd_auto - Jd_numerical)
        if self.verbose:
            print(f"Jd_auto:\n{Jd_auto}")
            print(f"Jd_numerical:\n{Jd_numerical}")
            print(f"|Jd_auto - Jd_numerical|: {err}")
        self.assertAlmostEqual(0., err, delta=1e-3)


class FrankaPrismaticJacobianTest(testing.TorchCudaTest):
    """Now that prismatic joints are supported, validate the Franka's prismatic finger joints."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.batch_size = 12
        cls.urdf_path = get_urdf_path("franka", "franka.urdf")
        cls.kinematics = Kinematics(cls.urdf_path, cls.batch_size)
        cls.q_torch = torch.tensor(
            [0.00, -1.3, 0.00, -2.87, 0.00, 2.00, 0.75, 0.02, 0.02], device="cuda")

    def validate_position_jacobian(self, link_name, delta=2e-4):
        link_index = self.kinematics.get_link_index(link_name)
        batch_q = wp.from_torch(self.q_torch.unsqueeze(0))

        self.kinematics.eval(batch_q, jacobians=True, thread_across_links=False)
        J = self.kinematics.batch_link_jacobians_torch[0, link_index, :, :].t()

        J_fd = self.kinematics.fd_position_jacobian_torch(self.q_torch, link_index)

        num_entries = J.numel()
        err = torch.linalg.norm(J_fd - J) / num_entries
        if self.verbose:
            print(f"\nLink: {link_name}")
            print(f"J:\n{J}")
            print(f"J_fd:\n{J_fd}")
            print(f"err: {err}")
        self.assertAlmostEqual(0., err, delta=delta)

    def test_franka_fingertip_jacobians(self):
        """Validate prismatic finger joint Jacobians (previously skipped with TODO)."""
        self.validate_position_jacobian("panda_leftfingertip", delta=2e-4)
        self.validate_position_jacobian("panda_rightfingertip", delta=2e-4)
        self.validate_position_jacobian("right_gripper", delta=2e-4)

    def test_franka_standard_vs_threaded(self):
        """Verify standard and threaded FK match for Franka with prismatic fingers."""
        batch_q = wp.from_torch(self.q_torch.repeat(self.batch_size, 1))

        self.kinematics.eval(batch_q, thread_across_links=False)
        fk_standard = self.kinematics.batch_link_transforms_torch.clone()

        self.kinematics.eval(batch_q, thread_across_links=True)
        fk_threaded = self.kinematics.batch_link_transforms_torch.clone()

        err = torch.linalg.norm(fk_standard - fk_threaded)
        if self.verbose:
            print(f"Franka standard vs threaded FK error: {err}")
        self.assertEqual(0., err)


if __name__ == "__main__":
    testing.setup_testing_framework("prismatic_test", init_warp=True, clear_warp_cache=False)
    testing.run_tests()
