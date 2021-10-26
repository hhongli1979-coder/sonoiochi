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
class ApplyAdadelta(Cell):
    def __init__(self, var, accum, accum_update):
        super().__init__()
        self.applyadadelta = op.ApplyAdadelta()
        self.var = var
        self.accum = accum
        self.accum_update = accum_update

    def construct(self, lr, rho, epsilon, grad):
        x = self.applyadadelta(self.var, self.accum, self.accum_update, lr, rho, epsilon, grad)
        return x


class ApplyAdadeltaFactory(OpsFactory):
    def __init__(self, var_shape, accum_shape, accum_update_shape, lr, rho, epsilon, grad,
                 dtype=np.float32):
        super().__init__(dtype=dtype)
        self.var = np.random.random(var_shape).astype(dtype)
        self.accum = np.random.random(accum_shape).astype(dtype)
        self.accum_update = np.random.random(accum_update_shape).astype(dtype)
        self.lr = lr
        self.rho = rho
        self.epsilon = epsilon
        self.grad = np.random.randn(*grad).astype(dtype)

    def forward_mindspore_impl_1(self, var, accum, accum_update, lr, rho, epsilon, grad):
        net = ApplyAdadelta(var, accum, accum_update)
        out = net(lr, rho, epsilon, grad)

    def forward_mindspore_impl(self):
        var = Parameter(Tensor(self.var), name="var")
        accum = Parameter(Tensor(self.accum), name="accum")
        accum_update = Parameter(Tensor(self.accum_update), name="accum_update")
        grad = Tensor(self.grad)
        lr = Tensor([self.lr], ms.float32)
        rho = Tensor([self.rho], ms.float32)
        epsilon = Tensor([self.epsilon], ms.float32)
        net = ApplyAdadelta(var, accum, accum_update)
        out = net(lr, rho, epsilon, grad)
        return out[0].asnumpy()

    def forward_tensorflow_impl(self):
        input_tf = tf.Variable((self.var))
        accum = tf.Variable(self.accum)
        accum_update = tf.Variable(self.accum_update)
        out = tf.raw_ops.ApplyAdadelta(var=input_tf, accum=accum, accum_update=accum_update,
                                       lr=self.lr, rho=self.rho, epsilon=self.epsilon,
                                       grad=self.grad)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(out)
        return out_tf.astype(self.dtype)

    def forward_cmp(self):
        out_tensorflow = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_tensorflow, out_mindspore, self.loss, self.loss)
