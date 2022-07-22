import numpy as np
import tensorflow as tf
from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore import Tensor
from ..share.meta import OpsFactory
from ..share.utils import allclose_nparray


class DynamicShapeBesselI0eNet(Cell):
    def __init__(self, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.BesselI0e = P.BesselI0e()
        self.axis = axis

    def construct(self, x, indices):
        unique_indices, _ = self.unique(indices)
        x = self.gather(x, unique_indices, self.axis)
        return self.BesselI0e(x)


class BesselI0eDynamicShapeMock(OpsFactory):
    def __init__(self, input_np, indices_np, loss=0.001):
        super().__init__()
        self.input_np = input_np
        self.indices_np = indices_np
        self.loss = loss

    def forward_mindspore_impl(self):
        ms_net = DynamicShapeBesselI0eNet()
        out_ms = ms_net(Tensor(self.input_np), Tensor(self.indices_np))
        return out_ms

    def forward_tensorflow_impl(self):
        unique_indices, _ = tf.unique(tf.constant(self.indices_np))
        out_gather = tf.gather(tf.constant(self.input_np),
                               unique_indices, True, axis=0)
        out_tf = tf.math.bessel_i0e(out_gather)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(out_tf)
        return out_tf

    def forward_cmp(self):
        out_tensorflow = self.forward_tensorflow_impl()
        out_ms = self.forward_mindspore_impl()
        allclose_nparray(out_tensorflow, out_ms.asnumpy(), self.loss, self.loss)


'''
TEST_SUMMARY: test BesselI0e with dynamic shape input, dtype=float32, 4d
'''


def test_dynamic_shape_besseli0e_4d_64x3x512x512_float32():
    input_np = (1 / (1 - np.random.random((64, 3, 512, 512))) - 1).astype(np.float32)
    indices_np = np.random.randint(0, 8, size=8)
    fact = BesselI0eDynamicShapeMock(input_np, indices_np, loss=0.0001)
    fact.forward_cmp()


