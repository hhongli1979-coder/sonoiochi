import tensorflow as tf
import numpy as np
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
from mindspore.ops import operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput


@wrap_op
class DepthToSpace(Cell):
    def __init__(self, block_size):
        super().__init__()
        self.depthtospace = op.DepthToSpace(block_size)

    def construct(self, x):
        return self.depthtospace(x)


class DepthToSpaceFactory(OpsFactory):
    def __init__(self, input_shape, block_size, dtype=np.float16):
        super().__init__(dtype=dtype)
        self.input_tf = np.random.randn(*input_shape).astype(dtype=np.float32)
        self.input_np = self.input_tf.astype(dtype=dtype)
        self.block_size = block_size
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        input_tensor = Tensor(self.input_np)
        net = DepthToSpace(self.block_size)
        out = net(input_tensor)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        x = tf.Variable(np.transpose(self.input_tf, (0, 2, 3, 1)).astype(np.float32))
        out = tf.compat.v1.depth_to_space(input=x, block_size=self.block_size)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(out)
        return out_tf.transpose(0, 3, 1, 2).astype(self.dtype)

    def grad_mindspore_impl(self):
        input_tensor = Tensor(self.input_np)
        net = DepthToSpace(self.block_size)
        net_grad = GradOfFirstInput(net)
        net_grad.set_train()
        out_grad = net_grad(input_tensor, Tensor(self.output_grad_np.astype(self.dtype)))
        return out_grad.asnumpy()

    def grad_tensorflow_impl(self):
        self.output_grad_np = np.random.randn(*self.forward_tensorflow_impl().shape).astype(
            np.float32)
        if (self.dtype == np.uint8 or self.dtype == np.uint16 or
                self.dtype == np.uint32 or self.dtype == np.uint64):
            self.output_grad_np = np.abs(self.output_grad_np)
        self.output_grad_np = self.output_grad_np.astype(self.dtype)
        dx = tf.compat.v1.space_to_depth(input=np.transpose(self.output_grad_np,
        (0, 2, 3, 1)).astype(np.float32), block_size=self.block_size)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(dx)
        return out_tf.transpose(0, 3, 1, 2).astype(self.dtype)

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_mindspore, out_tf, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_tf = self.grad_tensorflow_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_tf, input_grad_mindspore, self.loss, self.loss)
