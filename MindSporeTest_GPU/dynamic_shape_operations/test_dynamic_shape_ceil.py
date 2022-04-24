from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore import Tensor
import numpy as np
import tensorflow as tf
from ..share.meta import MetaFactory
from ..share.utils import allclose_nparray


class DynamicShapeCeilNet(Cell):
    def __init__(self, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.ceil = P.Ceil()
        self.axis = axis

    def construct(self, x, indices):
        unique_indices, _ = self.unique(indices)
        x = self.gather(x, unique_indices, self.axis)
        return self.ceil(x)


class CeilDynamicShapeFactory(MetaFactory):
    def __init__(self, input_np, indices_np, loss=0.0):
        super().__init__()
        self.input_np = input_np
        self.indices_np = indices_np
        self.loss = loss

    def forward_mindspore_impl(self):
        ms_net = DynamicShapeCeilNet()
        out_ms = ms_net(Tensor(self.input_np), Tensor(self.indices_np))
        return out_ms

    def forward_tensorflow_impl(self):
        unique_indices, _ = tf.unique(tf.constant(self.indices_np))
        out_gather = tf.gather(tf.constant(self.input_np, dtype=tf.float32), unique_indices, axis=0)
        out_tf = tf.math.ceil(out_gather)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(out_tf)
        return out_tf

    def forward_cmp(self):
        out_ms = self.forward_mindspore_impl()
        out_tensorflow = self.forward_tensorflow_impl()
        allclose_nparray(out_tensorflow, out_ms.asnumpy(), self.loss, self.loss)


'''
TEST_SUMMARY: test ceil with dynamic shape input, dtype=float32, 4d
'''


def test_dynamic_shape_ceil_4d_float32():
    input_np = np.random.randn(88, 18, 28, 38).astype(np.float32)
    indices_np = np.random.randint(0, 88, size=88)
    fact = CeilDynamicShapeFactory(input_np, indices_np, loss=0.0001)
    fact.forward_cmp()
