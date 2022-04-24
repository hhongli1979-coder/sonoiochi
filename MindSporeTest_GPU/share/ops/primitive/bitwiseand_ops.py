from ...utils import allclose_nparray
from ...meta import OpsFactory
from mindspore.nn import Cell
import mindspore.ops.operations as op
from mindspore import Tensor
import numpy as np
import tensorflow as tf


class BitwiseAnd(Cell):
    def __init__(self):
        super().__init__()
        self.bitwiseand = op.BitwiseAnd()

    def construct(self, input_x1, input_x2):
        return self.bitwiseand(input_x1, input_x2)


class BitwiseAndFactory(OpsFactory):
    def __init__(self, input_shape_x1, input_shape_x2, dtype1=np.int16, dtype2=np.int16,
                 dtype=np.float16):
        super().__init__(dtype=dtype)
        self.input_np_x1 = np.random.randn(*input_shape_x1).astype(dtype1)
        self.input_np_x2 = np.random.randn(*input_shape_x2).astype(dtype2)
        self.dtype = dtype

    def forward_mindspore_impl(self):
        input_me_x1 = Tensor(self.input_np_x1)
        input_me_x2 = Tensor(self.input_np_x2)
        net = BitwiseAnd()
        out = net(input_me_x1, input_me_x2)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        input_tf_x1 = tf.Variable(self.input_np_x1)
        input_tf_x2 = tf.Variable(self.input_np_x2)
        op = tf.bitwise.bitwise_and(input_tf_x1, input_tf_x2)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out = sess.run(op)
        return out

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf, out_me, self.loss, self.loss)
