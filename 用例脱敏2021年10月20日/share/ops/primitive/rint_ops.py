import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
import numpy as np


@wrap_op
class Rint(Cell):
    def __init__(self):
        super().__init__()
        self.op = op.Rint()

    def construct(self, input):
        return self.op(input)


class RintFactory(OpsFactory):
    def __init__(self, input_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype)

    def forward_mindspore_impl(self):
        input = Tensor(self.input_np)
        net = Rint()
        out = net(input)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        out = tf.math.rint(self.input_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = out.eval(session=sess)
        return out_tf

    def forward_cmp(self):
        input_tf = self.forward_tensorflow_impl()
        input_mindspore = self.forward_mindspore_impl()
        allclose_nparray(input_tf, input_mindspore, self.loss, self.loss)
