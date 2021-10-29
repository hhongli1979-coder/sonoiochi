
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
class ApplyPowerSign(Cell):
    def __init__(self, var, m, lr, logbase, sign_decay, beta):
        super().__init__()
        self.applypowersign = op.ApplyPowerSign()
        self.var = var
        self.m = m
        self.lr = lr
        self.logbase = logbase
        self.sign_decay = sign_decay
        self.beta = beta

    def construct(self, grad):
        x = self.applypowersign(self.var, self.m, self.lr, self.logbase, self.sign_decay, self.beta,
                                grad)
        return x


class ApplyPowerSignFactory(OpsFactory):
    def __init__(self, var_shape, m_shape, lr, logbase, sign_decay, beta, grad, dtype=np.float32,
                 dtype1=ms.float32):
        super().__init__(dtype=dtype)
        self.var = np.random.randn(*var_shape).astype(dtype) * 0.001
        self.m = np.random.randn(*m_shape).astype(dtype)
        self.lr = lr
        self.logbase = logbase
        self.sign_decay = sign_decay
        self.beta = beta
        self.grad = np.random.randn(*grad).astype(dtype)
        self.dtype = dtype
        self.dtype1 = dtype1

    def forward_mindspore_impl(self):
        var = Parameter(Tensor(self.var), name="var")
        m = Parameter(Tensor(self.m), name="m")
        grad = Tensor(self.grad)
        lr = Tensor([self.lr], self.dtype1)
        logbase = Tensor([self.logbase], self.dtype1)
        sign_decay = Tensor([self.sign_decay], self.dtype1)
        beta = Tensor([self.beta], self.dtype1)
        net = ApplyPowerSign(var, m, lr, logbase, sign_decay, beta)
        out = net(grad)
        return out[0].asnumpy()

    def forward_tensorflow_impl(self):
        input_tf = tf.Variable(self.var)
        m_tf = tf.Variable(self.m)
        out = tf.raw_ops.ApplyPowerSign(var=input_tf, m=m_tf, lr=self.lr, logbase=self.logbase,
                                        sign_decay=self.sign_decay, beta=self.beta, grad=self.grad)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(out)
        return out_tf.astype(self.dtype)

    def forward_cmp(self):
        out_tensorflow = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_tensorflow, out_mindspore, self.loss, self.loss)
