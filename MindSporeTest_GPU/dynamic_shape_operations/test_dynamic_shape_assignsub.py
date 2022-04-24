from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore import Tensor
from mindspore import Parameter
import numpy as np
from ..share.meta import MetaFactory
from ..share.utils import allclose_nparray
import tensorflow as tf


class AssignSubDynamicShapeNetMS(Cell):
    def __init__(self, ref, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.assign_sub = P.AssignSub()
        self.axis = axis
        self.ref = Parameter(ref)

    def construct(self, x, indices):
        unique_indices, _ = self.unique(indices)
        x = self.gather(x, unique_indices, self.axis)
        self.assign_sub(self.ref, x)
        return self.ref


class AssignSubDynamicShapeFactory(MetaFactory):
    def __init__(self, input_ref_np, input_value_np, indices_np, loss=0.0001):
        super().__init__()
        self.input_ref_np = input_ref_np
        self.input_value_np = input_value_np
        self.indices_np = indices_np
        self.loss = loss

    def forward_mindspore_impl(self):
        ms_net = AssignSubDynamicShapeNetMS(Tensor(self.input_ref_np))
        out_ms = ms_net(Tensor(self.input_value_np), Tensor(self.indices_np))
        return out_ms

    def forward_tensorflow_impl(self):
        ref = tf.Variable(self.input_ref_np)
        unique_indices, _ = tf.unique(tf.constant(self.indices_np))
        value = tf.gather(tf.Variable(self.input_value_np), unique_indices, 0)
        out = tf.raw_ops.AssignSub(ref=ref, value=value, name=None)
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
TEST_SUMMARY: test assign_sub with dynamic shape input, dtype=float32, 4d
'''


def test_dynamic_shape_assignsub_4d_float32():
    input_ref_np = np.random.randn(8, 8, 8, 8).astype(np.float32)
    input_value_np = np.random.randn(8, 8, 8, 8).astype(np.float32)
    indices_np = np.array([i for i in range(0, 8)]).astype(np.int32)
    fact = AssignSubDynamicShapeFactory(input_ref_np, input_value_np, indices_np)
    fact.forward_cmp()


