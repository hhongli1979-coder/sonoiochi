import tensorflow as tf
import numpy as np
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore as ms
from mindspore.ops import operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from mindspore.common.parameter import Parameter


@wrap_op
class ApplyAdaMax(Cell):
    def __init__(self, var, m, v):
        super().__init__()
        self.applyadamax = op.ApplyAdaMax()
        self.var = var
        self.m = m
        self.v = v

    def construct(self, beta1_power, lr, beta1, beta2, epsilon, grad):
        x = self.applyadamax(self.var, self.m, self.v, beta1_power, lr, beta1, beta2, epsilon, grad)
        return x


class ApplyAdaMaxFactory(OpsFactory):
    def __init__(self, var_shape, m_shape, v_shape, beta1_power, lr, beta1, beta2, epsilon, grad,
                 dtype=np.float32):
        super().__init__(dtype=dtype)
        self.var = np.random.randn(*var_shape).astype(dtype)
        self.m = np.random.randn(*m_shape).astype(dtype)
        self.v = np.random.randn(*v_shape).astype(dtype)
        self.beta1_power = beta1_power
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.grad = np.random.randn(*grad).astype(dtype)

    def forward_mindspore_impl_1(self, var, m, v, beta1_power, lr, beta1, beta2, epsilon, grad):
        net = ApplyAdaMax(var, m, v)
        out = net(beta1_power, lr, beta1, beta2, epsilon, grad)

    def forward_mindspore_impl(self):
        var = Parameter(Tensor(self.var), name="var")
        m = Parameter(Tensor(self.m), name="m")
        v = Parameter(Tensor(self.v), name="v")
        grad = Tensor(self.grad)
        beta1_power = Tensor([self.beta1_power], ms.float32)
        lr = Tensor([self.lr], ms.float32)
        beta1 = Tensor([self.beta1], ms.float32)
        beta2 = Tensor([self.beta2], ms.float32)
        epsilon = Tensor([self.epsilon], ms.float32)
        net = ApplyAdaMax(var, m, v)
        out = net(beta1_power, lr, beta1, beta2, epsilon, grad)
        return out[0].asnumpy()

    def forward_tensorflow_impl(self):
        input_tf = tf.Variable(self.var)
        m = tf.Variable(self.m)
        v = tf.Variable(self.v)
        out = tf.raw_ops.ApplyAdaMax(var=input_tf, m=m, v=v, beta1_power=self.beta1_power,
                                     lr=self.lr, beta1=self.beta1, beta2=self.beta1,
                                     epsilon=self.epsilon, grad=self.grad)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(out)
        return out_tf.astype(self.dtype)

    def forward_cmp(self):
        out_tensorflow = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_tensorflow, out_mindspore, self.loss, self.loss)
