import numpy as np
import tensorflow as tf
import mindspore.nn as nn
from mindspore import Tensor
from ...meta import OpsFactory
from mindspore.common import dtype_to_nptype
from ...utils import allclose_nparray
from ...grad import GradOfFirstInput


class Roll(nn.Roll):
    def __init__(self, shift, axis):
        super().__init__(shift, axis)


class RollMock(OpsFactory):
    def __init__(self, attributes=None, inputs=None, grads=None):
        self.ms_type = inputs[0].dtype
        super().__init__(dtype=dtype_to_nptype(self.ms_type))
        self.shift = attributes['shift']
        self.axis = attributes['axis']

        self.input_x = inputs[0]
        self.input_x_np = inputs[0].asnumpy()

        if grads is None or len(grads) == 0:
            self.out_grad_np = None
        else:
            self.out_grad_np = grads[0].asnumpy()

    def forward_mindspore_impl(self):
        net = Roll(shift=self.shift, axis=self.axis)
        out = net(self.input_x)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        graph = tf.Graph()
        with graph.as_default():
            out = tf.roll(self.input_x_np, self.shift, self.axis)
            init = tf.compat.v1.global_variables_initializer()
            with tf.compat.v1.Session() as sess:
                sess.run(init)
                out_tf = sess.run(out)
        return out_tf

    def grad_mindspore_impl(self):
        if self.out_grad_np is None:
            self.out_grad_np = self.forward_tensorflow_impl()
        net = Roll(shift=self.shift, axis=self.axis)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(self.input_x, Tensor(self.out_grad_np))
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        input_tf = tf.Variable(self.input_x_np.copy().astype(np.float32))
        net = tf.roll(input_tf, self.shift, self.axis)
        grad_net = tf.gradients(net, [input_tf],
                                grad_ys=self.out_grad_np.copy().astype(np.float32))
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(grad_net)
        return np.array(out[0]).astype(self.dtype)

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_tensorflow = self.forward_tensorflow_impl()
        allclose_nparray(out_tensorflow, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_mindspore = self.grad_mindspore_impl()
        input_grad_tensorflow = self.grad_tensorflow_impl()
        allclose_nparray(input_grad_tensorflow, input_grad_mindspore, self.loss, self.loss)
