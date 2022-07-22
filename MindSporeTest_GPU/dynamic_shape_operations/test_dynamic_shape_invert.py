from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore import Tensor
import numpy as np
from ..share.meta import MetaFactory
from ..share.utils import allclose_nparray
import tensorflow as tf
import mindspore


class InvertDynamicShapeNet(Cell):
    def __init__(self, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.invert = P.Invert()
        self.axis = axis
        self.cast = P.Cast()

    def construct(self, x, indices):
        xdtype = x.dtype
        x2 = self.cast(x, mindspore.int32)
        unique_indices, _ = self.unique(indices)
        x2 = self.gather(x2, unique_indices, self.axis)
        x = self.cast(x2, xdtype)
        return self.invert(x)


class InvertDynamicShapeFactory(MetaFactory):
    def __init__(self, input_x_np, indices_np, loss=0.0):
        super().__init__()
        self.input_x_np = input_x_np
        self.indices_np = indices_np
        self.loss = loss

    def forward_mindspore_impl(self):
        ms_net = InvertDynamicShapeNet()
        out_ms = ms_net(Tensor(self.input_x_np), Tensor(self.indices_np))
        return out_ms

    def forward_tensorflow_impl(self):
        tf.compat.v1.disable_eager_execution()
        unique_indices, _ = tf.unique(tf.constant(self.indices_np))
        x = tf.gather(tf.constant(self.input_x_np), unique_indices, 0)
        out = tf.raw_ops.Invert(x=x, name=None)

        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(out)
        return out_tf

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_ms = self.forward_mindspore_impl()
        allclose_nparray(out_tf, out_ms.asnumpy(), self.loss, self.loss)


'''
TEST_SUMMARY: test invert with dynamic shape input, dtype=int16, 4d
'''


def test_dynamic_shape_invert_4d_int16():
    input_x_np = np.random.randn(18, 18, 28, 28).astype(np.int16)
    indices_np = np.random.randint(0, 18, size=18).astype(np.int32)
    fact = InvertDynamicShapeFactory(input_x_np, indices_np)
    fact.forward_cmp()


