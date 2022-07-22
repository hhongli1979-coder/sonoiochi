import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...meta import OpsFactory
import numpy as np


class ApproximateEqual(Cell):
    def __init__(self):
        super().__init__()
        self.ApproximateEqual = op.ApproximateEqual()

    def construct(self, left_input, right_input):
        return self.ApproximateEqual(left_input, right_input)


class ApproximateEqualFactory(OpsFactory):
    def __init__(self, input_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.left_input_np = np.random.randn(*input_shape).astype(dtype)
        self.right_input_np = np.random.randn(*input_shape).astype(dtype)

    def forward_mindspore_impl(self):
        left_input = Tensor(self.left_input_np)
        right_input = Tensor(self.right_input_np)
        net = ApproximateEqual()
        out = net(left_input, right_input)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        x = tf.Variable(self.left_input_np.astype(np.float32))
        y = tf.Variable(self.right_input_np.astype(np.float32))
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(tf.raw_ops.ApproximateEqual(x=x, y=y))
        if self.dtype != np.float32:
            out.astype(np.float16)
        return out

    def forward_cmp(self):
        out_standard = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_standard[0], out_mindspore[0], self.loss, self.loss)
