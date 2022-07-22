from ..share.utils import allclose_nparray
from mindspore.nn import Cell
import numpy as np
from ..share.meta import MetaFactory
import mindspore.ops.operations as op
from mindspore import Tensor
import tensorflow as tf
import mindspore


class DynamicShapeBitwiseOrNet(Cell):
    def __init__(self, axis=0):
        super().__init__()
        self.unique = op.Unique()
        self.gather = op.Gather()
        self.bitwiseor = op.BitwiseOr()
        self.cast = op.Cast()
        self.axis = axis

    def construct(self, input_x1, input_x2, indices):
        x1dtype = input_x1.dtype
        x2dtype = input_x2.dtype
        temp_x1 = self.cast(input_x1, mindspore.int32)
        temp_x2 = self.cast(input_x2, mindspore.int32)
        unique_indices, _ = self.unique(indices)
        x1 = self.gather(temp_x1, unique_indices, self.axis)
        x2 = self.gather(temp_x2, unique_indices, self.axis)
        x1 = self.cast(x1, x1dtype)
        x2 = self.cast(x2, x2dtype)
        return self.bitwiseor(x1, x2)


class BitwiseOrDynamicShapeFactory(MetaFactory):
    def __init__(self, input_np_x1, input_np_x2, indices_np, dtype1=np.int32,
                 dtype2=np.int32, loss=0.0001):
        super().__init__()
        self.input_np_x1 = input_np_x1.astype(dtype1)
        self.input_np_x2 = input_np_x2.astype(dtype2)
        self.indices_np = indices_np
        self.loss = loss

    def forward_mindspore_impl(self):
        input_me_x1 = Tensor(self.input_np_x1)
        input_me_x2 = Tensor(self.input_np_x2)
        input_me_indices = Tensor(self.indices_np)
        net = DynamicShapeBitwiseOrNet()
        out = net(input_me_x1, input_me_x2, input_me_indices)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        unique_indices, _ = tf.unique(tf.constant(self.indices_np))
        x1_gather = tf.gather(tf.constant(self.input_np_x1), unique_indices, True, axis=0)
        x2_gather = tf.gather(tf.constant(self.input_np_x2), unique_indices, True, axis=0)
        if x1_gather.dtype != x2_gather.dtype:
            x2_gather = tf.cast(x2_gather, dtype=x1_gather.dtype)
        out_tf = tf.bitwise.bitwise_or(x1_gather, x2_gather)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(out_tf)
        return out_tf

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf, out_me, self.loss, self.loss)


'''
TEST_SUMMARY: test inv with dynamic shape input, dtype=int32, 4d

PreCondition:
1. install mindspore whl
2. set env variables to specify mode

Test Steps:
1. The initialization data shape=(8, 8, 8, 8) and the data type is int32.
2. Instantiation constructor for forward propagation

Expected Result:
1. forward return pass
'''


def test_dynamic_shape_bitwiseor_4d_int32():
    input_np_x1 = np.random.randn(8, 8, 8, 8)
    input_np_x2 = np.random.randn(8, 8, 8, 8)
    indices_np = np.random.randint(0, 8, size=8)
    fact = BitwiseOrDynamicShapeFactory(input_np_x1, input_np_x2, indices_np,
                                        dtype1=np.int32, dtype2=np.int32)
    fact.forward_cmp()
