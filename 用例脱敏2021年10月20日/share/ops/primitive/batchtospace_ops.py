import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
import numpy as np


@wrap_op
class BatchToSpace(Cell):
    def __init__(self, block_size, crops):
        super().__init__()
        self.op = op.BatchToSpace(block_size, crops)

    def construct(self, x):
        return self.op(x)


class BatchToSpaceFactory(OpsFactory):
    def __init__(self, input_shape, block_size, crops, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype=dtype)
        self.block_size = block_size
        self.crops = crops
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        input1 = Tensor(self.input_np)
        net = BatchToSpace(self.block_size, self.crops)
        out = net(input1)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        tf_version = tf.__version__
        if tf_version == "1.15.0":
            net = tf.batch_to_space(input=self.input_np.transpose(0, 2, 3, 1),
                                    block_size=self.block_size, crops=self.crops)
        else:
            net = tf.batch_to_space(input=self.input_np.transpose(0, 2, 3, 1),
                                    block_shape=self.block_size, crops=self.crops)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(net)
        return out.transpose(0, 3, 1, 2)

    def grad_mindspore_impl(self):
        self.output_grad_np = self.forward_tensorflow_impl()
        input1 = Tensor(self.input_np)
        net = BatchToSpace(self.block_size, self.crops)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(input1, Tensor(self.output_grad_np))
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        tf_version = tf.__version__
        if tf_version == "1.15.0":
            net = tf.space_to_batch(input=self.output_grad_np.transpose(0, 2, 3, 1),
                                    block_shape=self.block_size, paddings=self.crops)
        else:
            net = tf.space_to_batch(input=self.output_grad_np.transpose(0, 2, 3, 1),
                                    block_shape=[self.block_size, self.block_size],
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
