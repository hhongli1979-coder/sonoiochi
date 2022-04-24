import tensorflow as tf
import numpy as np
from mindspore.ops import operations as op
from mindspore.nn import Cell
from mindspore import Tensor
from ...utils import allclose_nparray
from ...meta import OpsFactory
from ...grad import GradOfFirstInput


class Softsign(Cell):
    def __init__(self):
        super().__init__()
        self.softsign = op.Softsign()

    def construct(self, input_x):
        return self.softsign(input_x)


class SoftsignFactory(OpsFactory):
    def __init__(self, input_x_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_x = np.random.randn(*input_x_shape).astype(dtype)
        self.output_grad_np = np.random.randn(*input_x_shape).astype(dtype)

    def forward_mindspore_impl(self):
        input_x = Tensor(self.input_x)
        net = Softsign()
        net.set_train()
        out = net(input_x)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        input_tf = tf.Variable(self.input_x.astype(self.dtype))
        out = tf.nn.softsign(input_tf)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(out)
        return out_tf

    def grad_mindspore_impl(self):
        input_me = Tensor(self.input_x.copy())
        output_grad_tensor = Tensor(self.output_grad_np)
        net = Softsign()
        grad_net = GradOfFirstInput(net)
        input_grad = grad_net(input_me, output_grad_tensor)
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        graph = tf.Graph()
        with graph.as_default():
            input_tf = tf.Variable(self.input_x, trainable=True)
            out = tf.nn.softsign(input_tf)
            dx = tf.gradients(ys=out, xs=tf.compat.v1.trainable_variables(), grad_ys=self.output_grad_np)
            with tf.compat.v1.Session() as sess:
                sess.run(tf.compat.v1.global_variables_initializer())
                out_tf = sess.run(dx)
            return out_tf[0]

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_tensorflow = self.forward_tensorflow_impl()
        allclose_nparray(out_tensorflow, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        out_grad_mindspore = self.grad_mindspore_impl()
        out_grad_tensorflow = self.grad_tensorflow_impl()
        allclose_nparray(out_grad_tensorflow, out_grad_mindspore, self.loss, self.loss)
