import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
import numpy as np


class Tan(Cell):
    def __init__(self):
        super().__init__()
        self.op = op.Tan()

    def construct(self, input):
        return self.op(input)


class TanFactory(OpsFactory):
    def __init__(self, input_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype=dtype)
        self.output_grad_np = np.random.randn(*input_shape).astype(dtype=dtype)

    def forward_mindspore_impl(self):
        input = Tensor(self.input_np)
        net = Tan()
        out = net(input)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        if self.dtype != np.float32:
            x = tf.Variable(self.input_np.astype(np.float32))
        else:
            x = tf.Variable(self.input_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(tf.tan(x))
        return out.astype(self.dtype)

    def grad_mindspore_impl(self):
        input = Tensor(self.input_np)
        output_grad = Tensor(self.output_grad_np)
        net = Tan()
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(input, output_grad)
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        if self.dtype != np.float32:
            x = tf.Variable(self.input_np.astype(np.float32))
        else:
            x = tf.Variable(self.input_np)
        net = tf.tan(x)
        train_net = tf.gradients(ys=net, xs=[x], grad_ys=self.output_grad_np.astype(np.float32))
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(train_net)
        return out[0].astype(self.dtype)

    def forward_cmp(self):
        out_standard = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_standard, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_tf = self.grad_tensorflow_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_tf, input_grad_mindspore, self.loss, self.loss)
