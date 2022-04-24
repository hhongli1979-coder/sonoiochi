from mindspore.common import dtype as mstype
from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore import Parameter
from mindspore import Tensor
import numpy as np
import tensorflow as tf
from ..share.meta import MetaFactory
from ..share.utils import allclose_nparray


class ApplyAdadeltaDynamicShapeNetMS(Cell):
    def __init__(self, var, accum, accum_update, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.applyadadelta = P.ApplyAdadelta()
        self.axis = axis
        self.var = Parameter(var, name="var")
        self.accum = Parameter(accum, name="accum")
        self.accum_update = Parameter(accum_update, name="accum_update")

    def construct(self, lr, rho, epsilon, grad, indices):
        unique_indices, _ = self.unique(indices)
        grad = self.gather(grad, unique_indices, self.axis)
        return self.applyadadelta(self.var, self.accum, self.accum_update, lr, rho, epsilon, grad)


class ApplyAdadeltaDynamicShapeFactory(MetaFactory):
    def __init__(self, var_np, accum_np, accum_updat_np, lr_np, rho_np, epsilon_np, grad_np,
                 indices_np,
                 dtype=mstype.float32, loss=0.0001):
        super().__init__()
        self.var_np = var_np
        self.accum_np = accum_np
        self.accum_update_np = accum_updat_np
        self.lr_np = lr_np
        self.rho_np = rho_np
        self.epsilon_np = epsilon_np
        self.grad_np = grad_np
        self.indices_np = indices_np
        self.dtype = dtype
        self.loss = loss

    def forward_tensorflow_impl(self):
        unique_indices, _ = tf.unique(self.indices_np)
        dtype = self.var_np.dtype
        var_tf = tf.Variable(self.var_np)
        accum_tf = tf.Variable(self.accum_np)
        accum_update_tf = tf.Variable(self.accum_update_np)
        grad_tf = tf.Variable(tf.gather(self.grad_np, unique_indices, 0), validate_shape=False)
        lr_tf = tf.constant(self.lr_np, dtype=dtype)
        rho_tf = tf.constant(self.rho_np, dtype=dtype)
        epsilon_tf = tf.constant(self.epsilon_np, dtype=dtype)
        out = tf.raw_ops.ApplyAdadelta(var=var_tf, accum=accum_tf, accum_update=accum_update_tf,
                                       lr=lr_tf, rho=rho_tf,
                                       epsilon=epsilon_tf, grad=grad_tf)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(out)
        return out_tf

    def forward_mindspore_impl(self):
        net = ApplyAdadeltaDynamicShapeNetMS(Tensor(self.var_np), Tensor(self.accum_np),
                                             Tensor(self.accum_update_np))
        out = net(Tensor([self.lr_np], self.dtype), Tensor([self.rho_np], self.dtype),
                  Tensor([self.epsilon_np], self.dtype), Tensor(self.grad_np),
                  Tensor(self.indices_np))
        return out[0].asnumpy()

    def forward_cmp(self):
        out_tensorflow = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_tensorflow, out_mindspore, self.loss, self.loss)


'''
TEST_SUMMARY: test applyadadelta with dynamic shape input, dtype=float16, 1d

PreCondition:
    1. install mindspore whl
    2. set env variables to specify the backend and mode
Test Steps:
    1. create a net which contains op applyadadelta
    2. give the input data: the type of input are float16, shape 1d
    3. compute mindspore and tensorflow forward result, then compare their results.
Expected Result:
    1. output return ok and the accuracy is consistent with the benchmark.
'''


def test_dynamic_shape_applyadadelta_1d_float16():
    var_np = np.random.random((8,)).astype(np.float16)
    accum_np = np.random.random((8,)).astype(np.float16)
    accum_updat_np = np.random.random((8,)).astype(np.float16)
    grad_np = np.random.randn(8).astype(np.float16)
    indices_np = np.array([i for i in range(0, 8)]).astype(np.int32)
    fact = ApplyAdadeltaDynamicShapeFactory(var_np, accum_np, accum_updat_np, 0.001, 0.0, 1e-6,
                                            grad_np, indices_np, dtype=mstype.float16, loss=0.001)
    fact.forward_cmp()


