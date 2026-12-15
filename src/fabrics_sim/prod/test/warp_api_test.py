# Copyright (c) 2022 NVIDIA CORPORATION.  All rights reserved.
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

""" Some simple tests to verify the warp API.

This file is used as a reference.
"""

import numpy as np
import warp as wp

import fabrics_sim.prod.test.testing as testing
from fabrics_sim.prod.test.warp_test_kernel import use_func_kernel, select_dim, out_dim


@wp.kernel
def use_func_kernel_local(
        x: wp.vec3,
        out: wp.array(dtype=float)):

    tid = wp.tid()
    if tid == out_dim():
        out[tid] = select_dim(x)


class WarpApiTest(testing.VerboseTest):
    def test_use_func_kernel(self):
        with wp.ScopedDevice("cuda"):
            x = wp.vec3(1.,2.,3.)
            out = wp.zeros(3, dtype=float)
            out_local = wp.zeros(3, dtype=float)

            wp.launch(kernel=use_func_kernel, dim=3, inputs=[x, out])
            wp.launch(kernel=use_func_kernel_local, dim=3, inputs=[x, out_local])

        print("module kernel result: {}".format(out))
        print(" local kernel result: {}".format(out_local))


@wp.kernel
def dfunc(
        # inputs
        x: wp.array(dtype=wp.vec3), # Should be declared with requires_grad=True
        v: wp.vec3, # Won't be automatically differentiating.
        # outputs
        y: wp.array(dtype=float)):
    """ Implements

        y = f(x) = cos(v'x)
        grad y = -sin(v'x) v
    """
    tid = wp.tid()
    score = wp.dot(v, x[tid])
    val = wp.cos(score)
    y[tid] = val


def make_selector(num_outputs, indices):
    select_index = np.zeros(num_outputs)
    for i in indices:
        select_index[i] = 1
    e = wp.array(select_index, dtype=float)
    return e


def expected_jacobian_np(x_np, v_np):
    batch_size = x_np.shape[0]
    J_expected = np.zeros((batch_size, 3))
    for i in range(batch_size):
        J_expected[i] = -np.sin(v_np.dot(x_np[i,:])) * v_np
    return J_expected


def wp_jacobian(tape, x, y):
    num_outputs = y.shape[0]
    print("num_outputs: {}".format(num_outputs))
    print("x:", x)
    print("y:", y)
    print("x.requires_grad: {}".format(x.requires_grad))
    print("y.requires_grad: {}".format(y.requires_grad))

    # Create a selector vector of all ones (i.e. select all the outputs). This calculates the
    # full Jacobian.
    e = make_selector(num_outputs=num_outputs, indices=range(num_outputs))
    tape.backward(grads={y:e})

    # This is the full autodiff Jacobian because we've selected all the dimensions.
    grads = tape.gradients[x]
    print("grads direct:\n{}".format(grads))
    return grads
    #return tape.gradients[x]


def wp_jacobian_experimental(tape, x, y):
    num_inputs = x.shape[0]
    num_outputs = y.shape[0]
    print("num_outputs: {}".format(num_outputs))
    print("x:", x)
    print("y:", y)
    print("x.requires_grad: {}".format(x.requires_grad))
    print("y.requires_grad: {}".format(y.requires_grad))

    # Create a selector vector of all ones (i.e. select all the outputs). This calculates the
    # full Jacobian.
    J_np = np.zeros((num_outputs, num_inputs))
    for i in range(num_outputs):
        e = make_selector(num_outputs=num_outputs, indices=[i])
        tape.backward(grads={y:e})
        grad = tape.gradients[x]
        J_np[i,:] = grad.numpy()
        tape.zero()

    return wp.array(J_np, dtype=float)
    # This is the full autodiff Jacobian because we've selected all the dimensions.
    #grads = tape.gradients[x]
    #print("grads direct:\n{}".format(grads))
    #return grads
    #return tape.gradients[x]


@wp.kernel
def dmap2d(
        # inputs
        x: wp.array(dtype=wp.vec3), # Should be declared with requires_grad=True
        v: wp.vec3, # Won't be automatically differentiating.
        # outputs
        y: wp.array(dtype=float)):
    """ Implements a 2d vector valued function.

        y = f(x) = [cos(v'x); sin(v'x)]

        J = [-sin(v'x) v'; cos(v'x) v]
    """
    tid = wp.tid()
    score = wp.dot(v, x[0])

    if tid == 0:
        y[tid] = wp.cos(score)
    elif tid == 1:
        y[tid] = wp.sin(score)

@wp.func
def manual_dot(v: wp.vec3, x: wp.array(dtype=float)):
    val = 0.
    for i in range(3):
        val += v[i] * x[i]
    return val

@wp.kernel
def dmap2d_floats(
        # inputs
        x: wp.array(dtype=float),
        v: wp.vec3,
        # outputs
        y: wp.array(dtype=float)):
    """ Implements a 2d vector valued function.

        y = f(x) = [cos(v'x); sin(v'x)]

        J = [-sin(v'x) v'; cos(v'x) v]
    """
    tid = wp.tid()
    #score = wp.dot(v, x[0])
    score = manual_dot(v, x)

    if tid == 0:
        y[tid] = wp.cos(score)
    elif tid == 1:
        y[tid] = wp.sin(score)


def expected_dmap2d_jacobian_np(x_np, v_np):
    num_inputs = x_np.shape[0]
    J_expected = np.zeros((2, num_inputs))

    score = v_np.dot(x_np)
    J_expected[0,:] = -np.sin(score) * v_np.T
    J_expected[1,:] = np.cos(score) * v_np.T
    return J_expected


class DMap(object):
    def launch_kernels(self, x, y):
        raise NotImplementedError()

    def eval_jacobian(self, x, y):
        x.requires_grad = True
        y.requires_grad = True

        tape = wp.Tape()
        with tape:
            self.launch_kernels(x, y)

        return wp_jacobian(tape, x, y)


class SimpleDMap(DMap):
    def __init__(self):
        v_np = np.array([.5, -.2, .8])
        self.v = wp.vec3(v_np[0], v_np[1], v_np[2])
        self.v_np = v_np

    def launch_kernels(self, x, y):
        if x.shape[0] != y.shape[0]:
            raise RuntimeError("x size {} doesn't match y size {}".format(x.shape[0], y.shape[0]))
        wp.launch(kernel=dfunc, dim=x.shape[0], inputs=[x, self.v], outputs=[y])


class SimpleDMap2d(DMap):
    def __init__(self):
        v_np = np.array([.5, -.2, .8])
        self.v = wp.vec3(v_np[0], v_np[1], v_np[2])
        self.v_np = v_np

    def launch_kernels(self, x, y):
        if y.shape[0] != 2:
            raise RuntimeError("y should be 2d. Received dim(y) = {}.".format(y.shape[0]))
        wp.launch(kernel=dmap2d, dim=2, inputs=[x, self.v], outputs=[y])

class SimpleDMap2dFloats(DMap):
    def __init__(self):
        v_np = np.array([.5, -.2, .8])
        self.v = wp.vec3(v_np[0], v_np[1], v_np[2])
        self.v_np = v_np

    def launch_kernels(self, x, y):
        if y.shape[0] != 2:
            raise RuntimeError("y should be 2d. Received dim(y) = {}.".format(y.shape[0]))
        wp.launch(kernel=dmap2d_floats, dim=2, inputs=[x, self.v], outputs=[y])


class WarpAutoDiffTest(testing.VerboseTest):
    def test_jacobian_autodiff(self):
        """ Simple test of the warp Jacobian autodiff API.
        """
        batch_size = 5
        np.random.seed(101)
        x_np = np.random.randn(batch_size, 3)
        v_np = np.array([.5, -.2, .8])
        x = wp.array(x_np, dtype=wp.vec3, device="cuda", requires_grad=True)
        v = wp.vec3(v_np[0], v_np[1], v_np[2])
        y = wp.zeros(batch_size, dtype=float, device="cuda", requires_grad=True)

        tape = wp.Tape()
        with tape:
            wp.launch(kernel=dfunc, dim=batch_size, inputs=[x, v], outputs=[y])

        ## Create a selector vector of all ones (i.e. select all the outputs). This calculates the
        ## full Jacobian.
        #e = make_selector(num_outputs=batch_size, indices=range(batch_size))
        #tape.backward(grads={y:e})

        ## This is the full autodiff Jacobian because we've selected all the dimensions.
        #J_auto = tape.gradients[x].numpy()
        J_auto = wp_jacobian(tape, x, y).numpy()
        if self.verbose:
            print("J_auto:\n{}".format(J_auto))

        # Now manually calculate the expectd Jacobian. 
        J_expected = np.zeros((batch_size, 3))
        for i in range(batch_size):
            J_expected[i] = -np.sin(v_np.dot(x_np[i,:])) * v_np
        if self.verbose:
            print("J_expected:\n{}".format(J_expected))

        # They should be the same (up to numerical precision).
        err = np.linalg.norm(J_auto - J_expected)
        if self.verbose:
            print("err: {}".format(err))
        self.assertAlmostEqual(0., err, delta=2e-7)

        tape.zero()

    def test_dmap(self):
        np.random.seed(101)

        phi = SimpleDMap()

        batch_size = 5
        x_np = np.random.randn(batch_size, 3)
        x = wp.array(x_np, dtype=wp.vec3, device="cuda")
        y = wp.zeros(batch_size, dtype=float, device="cuda")
        
        J = phi.eval_jacobian(x, y)
        if self.verbose:
            print("x:\n{}".format(x))
            print("y:\n{}".format(y))
            print("J:\n{}".format(J))

        J_expected = expected_jacobian_np(x_np, phi.v_np)
        if self.verbose:
            print("J_expected:\n{}".format(J_expected))

        # They should be the same (up to numerical precision).
        err = np.linalg.norm(J.numpy() - J_expected)
        if self.verbose:
            print("err: {}".format(err))
        self.assertAlmostEqual(0., err, delta=2e-7)

    def test_dmap2d(self):
        np.random.seed(101)

        phi = SimpleDMap2d()

        x_np = np.random.randn(1, 3)
        x = wp.array(x_np, dtype=wp.vec3, device="cuda")
        y = wp.zeros(2, dtype=float, device="cuda")
        
        J = phi.eval_jacobian(x, y)
        if self.verbose:
            print("x:\n{}".format(x))
            print("y:\n{}".format(y))
            print("J:\n{}".format(J))

        #J_expected = expected_jacobian_np(x_np, phi.v_np)
        #if self.verbose:
        #    print("J_expected:\n{}".format(J_expected))

        ## They should be the same (up to numerical precision).
        #err = np.linalg.norm(J.numpy() - J_expected)
        #if self.verbose:
        #    print("err: {}".format(err))
        #self.assertAlmostEqual(0., err, delta=2e-7)

    def test_dmap2d_floats_manual(self):
        np.random.seed(101)

        v_np = np.array([.5, -.2, .8])
        v = wp.vec3(v_np[0], v_np[1], v_np[2])

        x_np = np.random.randn(3)
        x = wp.array(x_np, dtype=float, device="cuda", requires_grad=True)
        y = wp.zeros(2, dtype=float, device="cuda", requires_grad=True)

        tape = wp.Tape()
        with tape:
            wp.launch(kernel=dmap2d_floats, dim=2, inputs=[x, v], outputs=[y])
        J = wp_jacobian_experimental(tape, x, y).numpy()
        if self.verbose:
            print("J:\n{}".format(J))

        J_expected = expected_dmap2d_jacobian_np(x_np, v_np)
        if self.verbose:
            print("J_expected:\n{}".format(J_expected))

        # They should be the same (up to numerical precision).
        err = np.linalg.norm(J - J_expected)
        if self.verbose:
            print("err: {}".format(err))
        self.assertAlmostEqual(0., err, delta=3e-7)


if __name__ == "__main__":
    testing.setup_testing_framework("warp_api_test", init_warp=True)
    testing.run_tests()
