import tensorflow as tf
import numpy as np
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as P
from mindspore.common.parameter import Parameter


@wrap_op
class ApplyProximalGradientDescent(Cell):
    def __init__(self, var, alpha, l1, l2):
        super().__init__()
        self.op = P.ApplyProximalGradientDescent()
        self.var = var
        self.alpha = alpha
        self.l1 = l1
        self.l2 = l2

    def construct(self, delta):
        return self.op(self.var, self.alpha, self.l1, self.l2, delta)


class ApplyProximalGradientDescentFactory(OpsFactory):
    def __init__(self, var_shape, delta_shape, alpha, l1, l2, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.l1 = l1
        self.l2 = l2
        self.alpha = alpha
        self.var_np = np.random.rand(*var_shape).astype(np.float32)
        self.delta_np = np.random.rand(*delta_shape).astype(dtype)

    def forward_mindspore_impl(self):
        var = Parameter(Tensor(self.var_np), name='var')
        delta = Tensor(self.delta_np)
        net = ApplyProximalGradientDescent(var, self.alpha, self.l1, self.l2)
        out = net(delta)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        var = tf.Variable(self.var_np)
        op = tf.raw_ops.ApplyProximalGradientDescent(var=var, alpha=self.alpha, l1=self.l1,
                                                     l2=self.l2,
                                                     delta=self.delta_np,
                                                     use_locking=False)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out = sess.run(op)
        return out

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf, out_me, self.loss, self.loss)
