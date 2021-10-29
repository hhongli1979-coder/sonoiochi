import tensorflow as tf
import numpy as np
from mindspore import Tensor
from mindspore.nn import Cell
from mindspore.ops import operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory


@wrap_op
class Invert(Cell):
    def __init__(self):
        super().__init__()
        self.invert = op.Invert()

    def construct(self, input):
        return self.invert(input)


class InvertFactory(OpsFactory):
    def __init__(self, input_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randint(-100, 100, input_shape).astype(dtype)

    def forward_mindspore_impl(self):
        input_me = Tensor(self.input_np)
        net = Invert()
        out = net(input_me)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        input_tf = tf.Variable(self.input_np.astype(self.dtype))
        out = tf.bitwise.invert(input_tf)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(out)
        return out_tf

    def forward_cmp(self):
        out_tensorflow = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_tensorflow, out_mindspore, self.loss, self.loss)
