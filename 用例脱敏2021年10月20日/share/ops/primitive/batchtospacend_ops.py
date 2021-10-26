import numpy as np
import tensorflow as tf
import mindspore.ops.operations as op
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput


@wrap_op
class BatchToSpaceND(Cell):
    def __init__(self, block_shape, crops):
        super().__init__()
        self.batchtospacend = op.BatchToSpaceND(block_shape, crops)

    def construct(self, input_x):
        x = self.batchtospacend(input_x)
        return x


class BatchToSpaceNDFactory(OpsFactory):
    def __init__(self, input_shape, block_shape, crops, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype=dtype)
        self.block_shape = block_shape
        self.crops = crops
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        input_me = Tensor(self.input_np)
        net = BatchToSpaceND(self.block_shape, self.crops)
        out = net(input_me)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        net = tf.compat.v1.batch_to_space_nd(self.input_np.transpose(0, 2, 3, 1),
                                   block_shape=self.block_shape, crops=self.crops)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(net)
        return out.transpose(0, 3, 1, 2)

    def grad_mindspore_impl(self):
        self.output_grad_np = self.forward_tensorflow_impl()
        input_me = Tensor(self.input_np)
        net = BatchToSpaceND(self.block_shape, self.crops)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(input_me, Tensor(self.output_grad_np))
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        net = tf.compat.v1.space_to_batch_nd(self.output_grad_np.transpose(0, 2, 3, 1),
                                   block_shape=self.block_shape,
                                   paddings=self.crops)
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
