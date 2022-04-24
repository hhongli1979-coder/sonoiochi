import tensorflow as tf
import numpy as np
import mindspore.ops.operations as op
from mindspore.nn import Cell
from mindspore.common.tensor import Tensor
from ...utils import allclose_nparray
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
tf.config.experimental.set_visible_devices([], 'GPU')


class ReverseV2(Cell):
    def __init__(self, axis):
        super().__init__()
        self.op = op.ReverseV2(axis)

    def construct(self, input_x):
        return self.op(input_x)


class ReverseV2Factory(OpsFactory):
    def __init__(self, input_x, axis, dtype=np.int32):
        super().__init__(dtype=dtype)
        self.input_x_np = np.random.randn(*input_x).astype(dtype)
        self.axis = axis
        self.dtype = dtype
        self.out_grad_np = np.random.randn(*input_x).astype(dtype=dtype)

    def forward_mindspore_impl(self):
        input_x = Tensor(self.input_x_np)
        net = ReverseV2(self.axis)
        out = net(input_x)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        x = tf.Variable(self.input_x_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(tf.reverse(tensor=x, axis=self.axis))
        return out

    def grad_mindspore_impl(self):
        input_x_me = Tensor(self.input_x_np)
        out_grad = Tensor(self.out_grad_np)
        net = ReverseV2(self.axis)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(input_x_me, out_grad)
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        tf.compat.v1.reset_default_graph()
        x = tf.Variable(self.input_x_np)
        net = tf.reverse(tensor=x, axis=self.axis)
        train_net = tf.gradients(ys=net, xs=x, grad_ys=self.out_grad_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tensorflow = sess.run(train_net)
        return out_tensorflow[0]

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_tf, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        out_grad_tensorflow = self.grad_tensorflow_impl()
        out_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(out_grad_tensorflow, out_grad_mindspore, self.loss, self.loss)
