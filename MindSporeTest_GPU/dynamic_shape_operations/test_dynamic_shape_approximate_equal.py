from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as P
from ..share.utils import allclose_nparray
import numpy as np
from ..share.meta import MetaFactory
import tensorflow as tf


class DynamicShapeApproximateEqualNet(Cell):
    def __init__(self, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.approximate_equal = P.ApproximateEqual()
        self.axis = axis

    def construct(self, left_input, right_input, indices):
        unique_indices, _ = self.unique(indices)
        x = self.gather(left_input, unique_indices, self.axis)
        y = self.gather(right_input, unique_indices, self.axis)
        return self.approximate_equal(x, y)


class DynamicShapeApproximateEqualFactory(MetaFactory):
    def __init__(self, input_x, input_y, indisces_np, dtype=np.float32, loss=0.0):
        super().__init__()
        self.left_input_np = input_x
        self.right_input_np = input_y
        self.indices_np = indisces_np
        self.dtype = dtype
        self.loss = loss

    def forward_mindspore_impl(self):
        left_input = Tensor(self.left_input_np)
        right_input = Tensor(self.right_input_np)
        net = DynamicShapeApproximateEqualNet()
        out = net(left_input, right_input, Tensor(self.indices_np))
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        left_input_np = self.left_input_np
        right_input_np = self.right_input_np
        data_type_dic = {'uint8': 0, 'int8': 1, 'int16': 2, 'int32': 3, 'int64': 4,
                         'float16': 5, 'float32': 6, 'float64': 7}
        if data_type_dic[str(left_input_np.dtype)] > data_type_dic[str(right_input_np.dtype)]:
            right_input_np = right_input_np.astype(left_input_np.dtype)
        elif data_type_dic[str(left_input_np.dtype)] < data_type_dic[str(right_input_np.dtype)]:
            left_input_np = left_input_np.astype(right_input_np.dtype)
        unique_indices, _ = tf.unique(tf.constant(self.indices_np))
        out_gather_x = tf.gather(tf.constant(left_input_np),
                                 unique_indices, True, axis=0)
        out_gather_y = tf.gather(tf.constant(right_input_np),
                                 unique_indices, True, axis=0)
        temp_dtype = out_gather_x.dtype
        if temp_dtype == tf.float16:
            out_gather_x = tf.cast(out_gather_x, dtype=tf.float32)
            out_gather_y = tf.cast(out_gather_y, dtype=tf.float32)
        out = tf.raw_ops.ApproximateEqual(x=out_gather_x, y=out_gather_y)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(out)
        if self.dtype != np.float32:
            out_tf.astype(np.float16)
        return out_tf

    def forward_cmp(self):
        out_standard = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_standard[0], out_mindspore[0], self.loss, self.loss)


'''
TEST_SUMMARY: test inv with dynamic shape input, dtype=float16,float32, 7d

PreCondition:
1. install mindspore whl
2. set env variables to specify mode

Test Steps:
1. The initialization data shape=(128, 8, 3, 2, 16, 23, 16) and 
    the data type is float16 and float32.
2. Instantiation constructor for forward propagation

Expected Result:
1. forward return pass
'''


def test_dynamic_shape_approximateequal_7d_float16_float32():
    input_x = np.random.randn(128, 8, 3, 2, 16, 23, 16).astype(np.float16)
    input_y = np.random.randn(128, 8, 3, 2, 16, 23, 16).astype(np.float32)
    indices_np = np.random.randint(0, 128, size=128)
    fact = DynamicShapeApproximateEqualFactory(input_x, input_y, indices_np, loss=0.0001)
    fact.forward_cmp()
