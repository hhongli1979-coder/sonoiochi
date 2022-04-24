import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...meta import OpsFactory
import numpy as np


class ParallelConcat(Cell):
    def __init__(self):
        super().__init__()
        self.parrelconcat = op.ParallelConcat()

    def construct(self, *inputs):
        return self.parrelconcat(inputs)


class ParallelConcatFactory(OpsFactory):
    def __init__(self, flag, input_shape, n, dtype=np.float32):
        super().__init__(dtype=np.float32)
        self.flag = flag
        self.input_shape = input_shape
        self.inputs = np.random.randn(*input_shape).astype(dtype)
        self.n = n

    def forward_mindspore_impl(self):
        input_list = []
        net = ParallelConcat()
        for i in range(self.n):
            input_list.append(Tensor(self.inputs))
        if self.flag:
            input_list = tuple(input_list)
        output = net(*input_list)
        return output.asnumpy()

    def forward_tensorflow_impl(self):
        shape = list(self.input_shape)
        shape[0] = self.n * shape[0]
        graph = tf.Graph()
        with graph.as_default():
            inputs = tf.constant(self.inputs)
            op = tf.raw_ops.ParallelConcat(values=[inputs] * self.n, shape=shape, name=None)
            with tf.compat.v1.Session() as sess:
                sess.run(tf.compat.v1.global_variables_initializer())
                output = sess.run(op)
        return output

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_pytorch = self.forward_tensorflow_impl()
        allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss, equal_nan=True)
