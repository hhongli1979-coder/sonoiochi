from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore import Tensor
import numpy as np
from tensorflow.python.ops import gen_math_ops
import tensorflow as tf
from mindspore import dtype as mstype
from ..share.meta import MetaFactory
from ..share.utils import allclose_nparray
from ..share.grad import GradOfFirstInput


class DynamicShapeInvNet(Cell):
    def __init__(self, indices, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.cast = P.Cast()
        self.inv = P.Inv()
        self.indices = indices
        self.axis = axis

    def construct(self, x):
        unique_indices, _ = self.unique(self.indices)
        dtype = x.dtype
        x = self.cast(x, mstype.float32)
        x = self.gather(x, unique_indices, self.axis)
        x = self.cast(x, dtype)
        return self.inv(x)


class InvDynamicShapeFactory(MetaFactory):
    def __init__(self, input_np, indices_np, loss=0.0001):
        super().__init__()
        self.input_np = input_np
        self.indices_np = indices_np
        self.loss = loss
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.axis = 0
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        ms_net = DynamicShapeInvNet(Tensor(self.indices_np))
        out_ms = ms_net(Tensor(self.input_np))
        return out_ms

    def forward_tensorflow_impl(self):
        unique_indices, _ = tf.unique(tf.constant(self.indices_np))
        out_gather = tf.gather(tf.constant(self.input_np), unique_indices, True, axis=0)
        out_tf = gen_math_ops.inv(out_gather)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(out_tf)
        out_tf[out_tf == np.inf] = 65500.
        out_tf[out_tf == -np.inf] = -65500.
        return out_tf

    def grad_mindspore_impl(self):
        net = DynamicShapeInvNet(Tensor(self.indices_np))
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()

        unique_indices, _ = self.unique(Tensor(self.indices_np))
        input_grad = grad_net(Tensor(self.input_np), Tensor(self.output_grad_np))
        input_grad = self.gather(input_grad, unique_indices, self.axis)
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        unique_indices, _ = tf.unique(tf.constant(self.indices_np))
        out_gather = tf.gather(tf.constant(self.input_np), unique_indices, True, axis=0)
        out_tf = gen_math_ops.inv(out_gather)
        tf_shape = tf.shape(out_tf)
        if self.output_grad_np is None:
            with tf.compat.v1.Session() as sess:
                tmp_shape = sess.run(tf_shape)
            shape = tuple(tmp_shape)
            self.output_grad_np = np.random.randn(*shape).astype(self.input_np.dtype)
        dx = tf.gradients(ys=out_tf, xs=out_gather, grad_ys=self.output_grad_np.copy())
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            grad_out_tf = sess.run(dx)
        grad_out_tf[0][grad_out_tf[0] == np.inf] = 65500.
        grad_out_tf[0][grad_out_tf[0] == -np.inf] = -65500.
        return np.array(grad_out_tf[0])

    def forward_cmp(self):
        out_ms = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf, out_ms.asnumpy(), self.loss, self.loss)

    def grad_cmp(self):
        input_grad_tf = self.grad_tensorflow_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_tf, input_grad_mindspore, self.loss, self.loss)


'''
TEST_SUMMARY: test inv with dynamic shape input, dtype=float32, 4d

PreCondition:
1. install mindspore whl
2. set env variables to specify mode

Test Steps:
1. The initialization data shape=(8, 8, 8, 8) and the data type is float16.
2. Instantiation constructor for forward propagation

Expected Result:
1. forward return pass
'''


def test_dynamic_shape_inv_4d_float32():
    input_x_np = np.random.randn(8, 8, 8, 8).astype(np.float32)
    indices_np = np.array([i for i in range(0, 8)]).astype(np.int32)
    fact = InvDynamicShapeFactory(input_x_np, indices_np)
    fact.forward_cmp()
    fact.grad_cmp()


