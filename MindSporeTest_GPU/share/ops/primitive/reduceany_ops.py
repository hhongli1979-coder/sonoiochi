from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...meta import OpsFactory
import numpy as np
import tensorflow as tf
tf.compat.v1.disable_eager_execution()


class ReduceAny(Cell):
    def __init__(self, axis, keep_dims):
        super().__init__()
        self.reduceany = op.ReduceAny(keep_dims=keep_dims)
        self.axis = axis

    def construct(self, input):
        return self.reduceany(input, self.axis)


class ReduceAnyFactory(OpsFactory):
    def __init__(self, input_shape, axis=(), keep_dims=False, dtype=bool):
        super().__init__(dtype=dtype)
        self.dtype = dtype
        num = np.random.randn(*input_shape).astype(dtype)
        self.input_np = num
        self.input = Tensor(self.input_np)
        self.axis = axis
        self.keep_dims = keep_dims
        self.out_grad_np = None
        self.shape = None

    def forward_mindspore_impl(self):
        net = ReduceAny(axis=self.axis, keep_dims=self.keep_dims)
        out = net(self.input)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        graph = tf.Graph()
        if self.axis == ():
            axis = None
        else:
            axis = self.axis
        with graph.as_default():
            input = tf.Variable(self.input_np, trainable=True)
            out_t = tf.reduce_any(input_tensor=input, axis=axis, keepdims=self.keep_dims)
            with tf.compat.v1.Session() as sess:
                sess.run(tf.compat.v1.global_variables_initializer())
                out = sess.run(out_t)
        return out

    def forward_cmp(self):
        out_tensorflow = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_tensorflow, out_mindspore, self.loss, self.loss)
