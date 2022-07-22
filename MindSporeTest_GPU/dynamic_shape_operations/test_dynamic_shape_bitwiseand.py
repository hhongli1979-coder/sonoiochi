from ..share.utils import allclose_nparray
from mindspore.nn import Cell
import numpy as np
from ..share.meta import MetaFactory
import mindspore.ops.operations as op
from mindspore import Tensor
import tensorflow as tf


class DynamicShapeBitwiseAndNet(Cell):
    def __init__(self, axis=0):
        super().__init__()
        self.unique = op.Unique()
        self.gather = op.Gather()
        self.bitwiseand = op.BitwiseAnd()
        self.axis = axis

    def construct(self, input_x1, input_x2, indices):
        unique_indices, _ = self.unique(indices)
        x1 = self.gather(input_x1, unique_indices, self.axis)
        x2 = self.gather(input_x2, unique_indices, self.axis)
        return self.bitwiseand(x1, x2)


class BitwiseAndDynamicShapeFactory(MetaFactory):
    def __init__(self, input_np_x1, input_np_x2, indices_np, dtype1=np.int32, dtype2=np.int32,
                 loss=0.0001):
        super().__init__()
        self.input_np_x1 = input_np_x1.astype(dtype1)
        self.input_np_x2 = input_np_x2.astype(dtype2)
        self.indices_np = indices_np
        self.loss = loss

    def forward_mindspore_impl(self):
        input_me_x1 = Tensor(self.input_np_x1)
        input_me_x2 = Tensor(self.input_np_x2)
        input_me_indices = Tensor(self.indices_np)
        net = DynamicShapeBitwiseAndNet()
        out = net(input_me_x1, input_me_x2, input_me_indices)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        input_np_x1 = self.input_np_x1
        input_np_x2 = self.input_np_x2
        data_type_dic = {'uint8': 0, 'int8': 1, 'int16': 2, 'int32': 3, 'int64': 4,
                         'float16': 5, 'float32': 6, 'float64': 7}
        if data_type_dic[str(input_np_x1.dtype)] > data_type_dic[str(input_np_x2.dtype)]:
            input_np_x2 = input_np_x2.astype(input_np_x1.dtype)
        elif data_type_dic[str(input_np_x1.dtype)] < data_type_dic[str(input_np_x2.dtype)]:
            input_np_x1 = input_np_x1.astype(input_np_x2.dtype)
        unique_indices, _ = tf.unique(tf.constant(self.indices_np))
        x1_gather = tf.gather(tf.constant(input_np_x1), unique_indices, True, axis=0)
        x2_gather = tf.gather(tf.constant(input_np_x2), unique_indices, True, axis=0)
        out_tf = tf.bitwise.bitwise_and(x1_gather, x2_gather)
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
TEST_SUMMARY: test inv with dynamic shape input, dtype=int32/int8, 7d

PreCondition:
1. install mindspore whl
2. set env variables to specify mode

Test Steps:
1. The initialization data shape=(128, 128, 32, 3, 16, 32, 12) and 
    the data type is int32 and int8.
2. Instantiation constructor for forward propagation

Expected Result:
1. forward return pass
'''


def test_dynamic_shape_bitwiseor_7d_int32_int8():
    input_np_x1 = np.random.randn(128, 12, 16, 3, 16, 5, 12)
    input_np_x2 = np.random.randn(128, 12, 16, 3, 16, 5, 12)
    indices_np = np.random.randint(0, 128, size=128)
    fact = BitwiseAndDynamicShapeFactory(input_np_x1, input_np_x2, indices_np,
                                         dtype1=np.int32, dtype2=np.int8)
    fact.forward_cmp()
