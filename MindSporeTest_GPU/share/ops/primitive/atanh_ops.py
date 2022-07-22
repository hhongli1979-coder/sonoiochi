import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...meta import OpsFactory
from ...grad import GradOfAllInputs
import numpy as np


class Atanh(Cell):
    def __init__(self):
        super().__init__()
        self.operator = op.Atanh()

    def construct(self, intput_x):
        return self.operator(intput_x)


class AtanhFactory(OpsFactory):
    def __init__(self, intput_x_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.intput_x_np = np.random.randint(
            -10000, 10000, size=intput_x_shape).astype(dtype) * 0.0001
        self.output_grad_np = np.random.randint(
            -100, 100, size=intput_x_shape).astype(dtype) * 0.1

    def forward_mindspore_impl(self):
        intput_x_me = Tensor(self.intput_x_np)
        net = Atanh()
        out = net(intput_x_me)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        net = tf.math.atanh(self.intput_x_np.astype(np.float32))
        with tf.compat.v1.Session() as sess:
            out = sess.run(net)
        return out.astype(self.dtype)

    def grad_mindspore_impl(self):
        intput_x_me = Tensor(self.intput_x_np)
        net = Atanh()
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        grad_out = grad_net(intput_x_me, Tensor(self.output_grad_np))
        return grad_out[0].asnumpy()

    def grad_tensorflow_impl(self):
        out_grad = self.output_grad_np.astype(np.float32)
        intput_x_tf = tf.Variable(self.intput_x_np.copy().astype(np.float32))
        net = tf.math.atanh(intput_x_tf)
        train_net = tf.gradients(ys=net, xs=intput_x_tf, grad_ys=out_grad)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(train_net)
        return out[0].astype(self.dtype)

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_mindspore, out_tf, self.loss, self.loss)

    def grad_cmp(self):
        intput_x_grad_tf = self.grad_tensorflow_impl()
        intput_x_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(intput_x_grad_mindspore, intput_x_grad_tf, self.loss, self.loss)
