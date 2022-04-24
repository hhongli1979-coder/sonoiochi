import numpy as np
import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ..share.utils import allclose_nparray
from ..share.meta import MetaFactory


class BitwiseXorDynamicShapeNet(Cell):
    def __init__(self, axis=0):
        super().__init__()
        self.unique = op.Unique()
        self.gather = op.Gather()
        self.bitwisexor = op.BitwiseXor()
        self.axis = axis

    def construct(self, input_x1, input_x2, indices):
        unique_indices, _ = self.unique(indices)
        x1 = self.gather(input_x1, unique_indices, self.axis)
        x2 = self.gather(input_x2, unique_indices, self.axis)
        return self.bitwisexor(x1, x2)


class BitwiseXorDynamicShapeFactory(MetaFactory):
    def __init__(self, input_np_x1, input_np_x2, indices_np,
                 dtype1=np.int32, dtype2=np.int32, loss=0.0001):
        super().__init__()
        self.input_np_x1 = input_np_x1.astype(dtype1)
        self.input_np_x2 = input_np_x2.astype(dtype2)
        self.indices_np = indices_np
        self.loss = loss

    def forward_mindspore_impl(self):
        input_me_x1 = Tensor(self.input_np_x1)
        input_me_x2 = Tensor(self.input_np_x2)
        input_me_indices = Tensor(self.indices_np)
        net = BitwiseXorDynamicShapeNet()
        out = net(input_me_x1, input_me_x2, input_me_indices)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        unique_indices, _ = tf.unique(tf.constant(self.indices_np))
        x1_gather = tf.gather(tf.constant(self.input_np_x1), unique_indices, True, axis=0)
        x2_gather = tf.gather(tf.constant(self.input_np_x2), unique_indices, True, axis=0)
        out_tf = tf.bitwise.bitwise_xor(x1_gather, x2_gather)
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
TEST_SUMMARY:动态shape算子BitwiseXor测试

PreCondition:
    1. install mindspore whl
    2. set env variables to specify the backend and mode

Test Steps:
    1. create a net which contains unique,gather,BitwiseXor for mindspore and tensorflow.
    2. giving the input data: input_shape_x1=input_shape_x2=(8, 8, 8, 8), indices_size=8
    3. compute mindspore and tensorflow grad tensorflow, compare their results.

Expected Result:
    1. Result is correct and no error.
'''


def test_dynamic_shape_bitwisexor_4d_int32():
    input_np_x1 = np.random.randn(8, 8, 8, 8)
    input_np_x2 = np.random.randn(8, 8, 8, 8)
    indices_np = np.random.randint(0, 8, size=8)
    fact = BitwiseXorDynamicShapeFactory(input_np_x1, input_np_x2,
                                         indices_np, dtype1=np.int32, dtype2=np.int32)
