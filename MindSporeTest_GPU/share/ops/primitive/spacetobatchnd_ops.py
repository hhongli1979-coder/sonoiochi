import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
import numpy as np


class SpaceToBatchND(Cell):
    def __init__(self, block_shape, padding):
        super().__init__()
        self.spacetobatchnd = op.SpaceToBatchND(block_shape, padding)

    def construct(self, input_x):
        return self.spacetobatchnd(input_x)


class SpaceToBatchNDFactory(OpsFactory):
    def __init__(self, input_shape, block_shape, padding, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype=dtype)
        self.block_shape = block_shape
        self.padding = padding
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        input_me = Tensor(self.input_np)
        net = SpaceToBatchND(self.block_shape, self.padding)
        out = net(input_me)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        net = tf.space_to_batch_nd(self.input_np.transpose(0, 2, 3, 1),
                                   block_shape=self.block_shape,
                                   paddings=self.padding)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(net)
        return out.transpose(0, 3, 1, 2)

    def grad_mindspore_impl(self):
        self.output_grad_np = self.forward_tensorflow_impl()
        input_me = Tensor(self.input_np)
        net = SpaceToBatchND(self.block_shape, self.padding)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(input_me, Tensor(self.output_grad_np))
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        net = tf.batch_to_space_nd(self.output_grad_np.transpose(0, 2, 3, 1),
                                   block_shape=self.block_shape,
                                   crops=self.padding)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(net)
        return out.transpose(0, 3, 1, 2)

    def forward_cmp(self):
        out_standard = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_standard, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        out_mindspore = self.grad_mindspore_impl()
        out_standard = self.grad_tensorflow_impl()
        allclose_nparray(out_standard, out_mindspore, self.loss, self.loss)
