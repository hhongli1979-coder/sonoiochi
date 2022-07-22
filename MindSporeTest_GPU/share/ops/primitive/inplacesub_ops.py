import tensorflow as tf
import numpy as np
import mindspore.ops.operations as op
from mindspore.nn import Cell
from mindspore.common.tensor import Tensor
from ...utils import allclose_nparray
from ...meta import OpsFactory


class InplaceSub(Cell):
    def __init__(self, indices):
        super().__init__()
        self.op = op.InplaceSub(indices)

    def construct(self, input_x, input_v):
        return self.op(input_x, input_v)


class InplaceSubFactory(OpsFactory):
    def __init__(self, input_shape, target_shape, indices, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_x_np = np.random.randn(*input_shape).astype(dtype)
        self.input_v_np = np.random.randn(*target_shape).astype(dtype)
        self.indices = indices
        self.dtype = dtype
        self.out_grad_np = np.random.randn(*input_shape).astype(dtype=dtype)

    def forward_mindspore_impl(self):
        input_x_np = Tensor(self.input_x_np)
        input_v_np = Tensor(self.input_v_np)
        net = InplaceSub(self.indices)
        out = net(input_x_np, input_v_np)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        x = tf.Variable(self.input_x_np)
        i = tf.Variable(self.indices)
        v = tf.Variable(self.input_v_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(tf.raw_ops.InplaceSub(x=x, i=i, v=v))
        return out.astype(self.dtype)

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_tf, out_mindspore, self.loss, self.loss)
