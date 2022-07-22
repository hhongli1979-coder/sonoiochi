import numpy as np
import mindspore.nn as mn
from mindspore import Tensor
from mindspore import Parameter
from mindspore.ops import operations as P
from ..share.meta import MetaFactory
from ..share.utils import allclose_nparray
import tensorflow as tf


class ApplyPowerSignDDynamicShapeNet(mn.Cell):
    def __init__(self, var, m, axis=0):
        super().__init__()
        self.apply_power_signd = P.ApplyPowerSign()
        self.var = Parameter(var, name="var")
        self.m = Parameter(m, name="m")
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.cast = P.Cast()
        self.axis = axis

    def construct(self, lr, log_base, sign_decay, beta, grad, indices):
        unique_indices, _ = self.unique(indices)
        grad_m = self.gather(grad, unique_indices, self.axis)
        return self.apply_power_signd(self.var, self.m, lr, log_base,
                                      sign_decay, beta, grad_m)


class ApplyPowerSignDDynamicShapeFactory(MetaFactory):
    def __init__(self, var, m, lr, log_base, sign_decay, beta, grad,
                 indices, dtype, loss=0.0001):
        super().__init__()
        self.var_np = var
        self.m_np = m
        self.lr_np = lr
        self.log_base_np = log_base
        self.sign_decay_np = sign_decay
        self.beta_np = beta
        self.grad_np = grad
        self.indices_np = indices
        self.dtype = dtype
        self.loss = loss

    def forward_mindspore_impl(self):
        net = ApplyPowerSignDDynamicShapeNet(var=self.var_np, m=self.m_np)
        output_a, output_b = net(Tensor(self.lr_np),
                                 Tensor(self.log_base_np),
                                 Tensor(self.sign_decay_np),
                                 Tensor(self.beta_np),
                                 Tensor(self.grad_np),
                                 Tensor(self.indices_np))
        return output_a.asnumpy(), output_b.asnumpy()

    def forward_tensorflow_impl(self):
        grad_t = self.grad_np
        lr_t = self.lr_np
        log_base_t = self.log_base_np
        sign_decay_t = self.sign_decay_np
        beta_t = self.beta_np
        indices_t, _ = tf.unique(self.indices_np)
        var_t = tf.gather(self.var_np.astype(np.float32), indices_t, 0)
        m_t = tf.gather(self.m_np.astype(np.float32), indices_t, 0)
        grad_t = tf.gather(grad_t.astype(np.float32), indices_t, 0)
        lr_t = np.array(lr_t).astype(np.float32).item()
        log_base_t = np.array(log_base_t).astype(np.float32).item()
        sign_decay_t = np.array(sign_decay_t).astype(np.float32).item()
        beta_t = np.array(beta_t).astype(np.float32).item()
        var_t = tf.Variable(var_t, validate_shape=False)
        m_t = tf.Variable(m_t, validate_shape=False)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            output = sess.run(
                tf.raw_ops.ApplyPowerSign(var=var_t, m=m_t, lr=lr_t,
                                          logbase=log_base_t,
                                          sign_decay=sign_decay_t,
                                          beta=beta_t, grad=grad_t))
        return output.astype(self.dtype)

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_tensorflow_a = self.forward_tensorflow_impl()
        allclose_nparray(out_tensorflow_a, out_mindspore[0], rtol=self.loss,
                         atol=self.loss, equal_nan=True)


'''
TEST_SUMMARY: test inv with dynamic shape input, dtype=float32, 7d

PreCondition:
1. install mindspore whl
2. set env variables to specify mode

Test Steps:
1. The initialization data shape=(128, 8, 8, 8, 8, 4, 6) and the data type is float32.
2. Instantiation constructor for forward propagation.

Expected Result:
1. forward return pass
'''


def test_dynamic_shape_applypowersignd_7d():
    var = np.random.randn(128, 8, 8, 8, 8, 4, 6).astype(np.float32)
    m = np.random.rand(128, 8, 8, 8, 8, 4, 6).astype(np.float32)
    lr = np.asscalar(np.random.rand(1).astype(np.float16))
    log_base = np.asscalar(np.random.rand(1).astype(np.float16))
    sign_decay = np.asscalar(np.random.rand(1).astype(np.float16))
    beta = np.asscalar(np.random.rand(1).astype(np.float16))
    grad = np.random.randn(128, 8, 8, 8, 8, 4, 6).astype(np.float32)
    indices = np.array([i for i in range(128)]).astype(np.int32)
    dtype = np.float32
    fact = ApplyPowerSignDDynamicShapeFactory(var=var, m=m, lr=lr, log_base=log_base,
                                              sign_decay=sign_decay, beta=beta,
                                              grad=grad, indices=indices, dtype=dtype)
    fact.forward_cmp()
