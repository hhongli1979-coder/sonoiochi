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
class ApplyAddSign(Cell):
    def __init__(self, var, m, lr, alpha, sign_decay, beta):
        super().__init__()
        self.applyaddsign = op.ApplyAddSign()
        self.var = var
        self.m = m
        self.lr = lr
        self.alpha = alpha
        self.sign_decay = sign_decay
        self.beta = beta

    def construct(self, grad):
        x = self.applyaddsign(self.var, self.m, self.lr, self.alpha, self.sign_decay, self.beta,
                              grad)
        return x


class ApplyAddSignFactory(OpsFactory):
    def __init__(self, var_shape, m_shape, lr, alpha, sign_decay, beta, grad, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.var = np.random.randn(*var_shape).astype(np.float32)
        self.m = np.random.randn(*m_shape).astype(np.float32)
        self.lr = lr
        self.alpha = alpha
        self.sign_decay = sign_decay
        self.beta = beta
        self.grad = np.random.randn(*grad).astype(dtype)

    def forward_mindspore_impl(self):
        var = Parameter(Tensor(self.var), name="var")
        m = Parameter(Tensor(self.m), name="m")
        grad = Tensor(self.grad)
        net = ApplyAddSign(var, m, self.lr, self.alpha, self.sign_decay, self.beta)
        out = net(grad)
        return out[0].asnumpy()

    def forward_tensorflow_impl(self):
        input_tf = tf.Variable(self.var)
        m = tf.Variable(self.m)
        out = tf.raw_ops.ApplyAddSign(var=input_tf, m=m, lr=self.lr, alpha=self.alpha,
                                      sign_decay=self.sign_decay, beta=self.beta, grad=self.grad)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(out)
        return out_tf.astype(self.dtype)

    def forward_cmp(self):
        out_tensorflow = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_tensorflow, out_mindspore, self.loss, self.loss)
