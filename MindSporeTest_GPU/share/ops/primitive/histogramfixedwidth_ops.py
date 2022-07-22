import tensorflow as tf
import numpy as np
import mindspore.ops.operations as op
from mindspore.nn import Cell
from mindspore.common.tensor import Tensor
from ...utils import allclose_nparray
from ...meta import OpsFactory


class HistogramFixedWidth(Cell):
    def __init__(self, nbins, dtype):
        super().__init__()
        self.op = op.HistogramFixedWidth(nbins=nbins, dtype=dtype)

    def construct(self, input_x, range):
        x = self.op(input_x, range)
        return x


class HistogramFixedWidthFactory(OpsFactory):
    def __init__(self, input_x, input_v, nbins, dtype, dtype1=np.float32):
        super().__init__(dtype=dtype1)
        self.input_x_np = np.random.randint(-9999999, 9999999, size=(input_x)).astype(dtype1)
        self.input_v_np = np.array(input_v).astype(dtype1)
        self.dtype = dtype
        self.nbins = nbins
        self.dtype1 = dtype1

    def forward_mindspore_impl(self):
        input_x_np = Tensor(self.input_x_np)
        range = Tensor(self.input_v_np)
        net = HistogramFixedWidth(self.nbins, self.dtype)
        out = net(input_x_np, range)

        return out.asnumpy()

    def forward_tensorflow_impl(self):
        x = tf.Variable(self.input_x_np)
        range = tf.Variable(self.input_v_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(
                tf.raw_ops.HistogramFixedWidth(values=x, value_range=range, nbins=self.nbins,
                                               dtype=self.dtype))
        return out.astype(self.dtype1)

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_tf, out_mindspore, self.loss, self.loss)
