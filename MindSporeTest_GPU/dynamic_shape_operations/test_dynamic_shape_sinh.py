import numpy as np
import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as P
from ..share.utils import allclose_nparray
from ..share.meta import MetaFactory


class DynamicShapeSinhNet(Cell):
    def __init__(self, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.sinh = P.Sinh()
        self.axis = axis

    def construct(self, x, indices):
        unique_indices, _ = self.unique(indices)
        x = self.gather(x, unique_indices, self.axis)
        return self.sinh(x)


class SinhDynamicShapeFactory(MetaFactory):
    def __init__(self, input_np, indices_np, dtype=np.float32, loss=0.0001):
        super().__init__()
        self.loss = loss
        self.input_np = input_np
        self.indices_np = indices_np
        self.dtype = dtype

    def forward_mindspore_impl(self):
        input_x = Tensor(self.input_np)
        net = DynamicShapeSinhNet()
        out = net(input_x, Tensor(self.indices_np))
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        unique_indices, _ = tf.unique(tf.constant(self.indices_np))
        out_gather = tf.gather(tf.constant(self.input_np),
                               unique_indices, True, axis=0)
        temp_dtype = out_gather.dtype
        out_gather = tf.cast(out_gather, dtype=tf.float32) \
            if temp_dtype == tf.float16 else out_gather
        out_tf = tf.cast(tf.math.sinh(out_gather), dtype=temp_dtype)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(out_tf)
        return out_tf

    def forward_cmp(self):
        out_tensorflow = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_tensorflow, out_mindspore, self.loss, self.loss)


'''
TEST_SUMMARY: test cosh with dynamic shape input, dtype=float16, 1d

PreCondition:
1. install mindspore whl
2. set env variables to specify mode

Test Steps:
1. The initialization data shape=(2,) and the data type is float16.
2. Instantiation constructor for forward propagation

Expected Result:
1. forward return pass
'''


def test_sinh_input_1d_float16():
    input_np = np.random.randn(2, ).astype(np.float16)
    indices_np = np.random.randint(0, 2, size=2)
    fact = SinhDynamicShapeFactory(input_np, indices_np, dtype=np.float16, loss=0.001)
    fact.forward_cmp()


