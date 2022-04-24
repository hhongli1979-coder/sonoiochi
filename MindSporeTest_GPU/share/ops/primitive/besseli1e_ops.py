import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
import numpy as np


class Besseli1e(Cell):
    def __init__(self):
        super().__init__()
        self.op = op.BesselI1e()

    def construct(self, inputs):
        return self.op(inputs)


class Besseli1eFactory(OpsFactory):
    def __init__(self, input_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*(input_shape)).astype(dtype)
        self.out_grad_np = None

    def forward_mindspore_impl(self):
        inputs = Tensor(self.input_np)
        net = Besseli1e()
        out = net(inputs)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        inputs = tf.Variable(self.input_np)
        net = tf.math.bessel_i1e(inputs)
        with tf.compat.v1.Session() as s:
            s.run(tf.compat.v1.global_variables_initializer())
            out = s.run(net)
        return out

    def grad_mindspore_impl(self):
        inputs = Tensor(self.input_np)
        output_grad = Tensor(self.out_grad_np)
        net = Besseli1e()
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(inputs, output_grad)
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        x = tf.Variable(self.input_np, trainable=True)
        self.out_grad_np = self.forward_tensorflow_impl()
        net = tf.math.bessel_i1e(x)
        train_net = tf.gradients(ys=net, xs=x, grad_ys=self.out_grad_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(train_net)
        return out[0]

    def forward_cmp(self):
        output_mindspore = self.forward_mindspore_impl()
        output_numpy = self.forward_tensorflow_impl()
        allclose_nparray(output_numpy, output_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_tf = self.grad_tensorflow_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_tf, input_grad_mindspore, self.loss, self.loss)
