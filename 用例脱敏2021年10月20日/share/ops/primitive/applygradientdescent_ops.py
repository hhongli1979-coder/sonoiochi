import tensorflow as tf
import numpy as np
from mindspore import Tensor
from mindspore.nn import Cell
from mindspore.ops import operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from mindspore.common.parameter import Parameter


@wrap_op
class ApplyGradientDescent(Cell):
    def __init__(self, var, alpha):
        super().__init__()
        self.applygradientdescent = op.ApplyGradientDescent()
        self.var = var
        self.alpha = alpha

    def construct(self, delta):
        x = self.applygradientdescent(self.var, self.alpha, delta)
        return x


class ApplyGradientDescentFactory(OpsFactory):
    def __init__(self, var_shape, alpha, delta, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.var = np.random.randn(*var_shape).astype(np.float32)
        self.var_ms = Parameter(Tensor(self.var), name="var")
        self.alpha = alpha
        self.delta = np.random.randn(*delta).astype(dtype)

    def forward_mindspore_impl(self, var_ms):
        var = var_ms
        alpha = self.alpha
        delta = Tensor(self.delta)
        net = ApplyGradientDescent(var, alpha)
        out = net(delta)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        input_tf = tf.Variable(self.var)
        out = tf.raw_ops.ApplyGradientDescent(var=input_tf, alpha=self.alpha, delta=self.delta)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(out)
        return out_tf.astype(self.dtype)

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl(self.var_ms)
        out_tensorflow = self.forward_tensorflow_impl()
        allclose_nparray(out_tensorflow, out_mindspore, self.loss, self.loss)
