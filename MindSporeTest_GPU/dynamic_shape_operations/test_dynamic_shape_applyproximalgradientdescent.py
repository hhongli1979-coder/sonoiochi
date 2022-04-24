import numpy as np
import tensorflow as tf
from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore import Tensor
from mindspore import Parameter
from ..share.meta import MetaFactory
from ..share.utils import allclose_nparray


class ApplyProximalGradientDescentDynamicShapeNetMS(Cell):
    def __init__(self, var, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.apply_proximal_gradient_descent = P.ApplyProximalGradientDescent()
        self.axis = axis
        self.var = Parameter(var, name="var")

    def construct(self, delta, alpha, l1, l2, indices):
        unique_indices, _ = self.unique(indices)
        delta = self.gather(delta, unique_indices, self.axis)
        return self.apply_proximal_gradient_descent(self.var, alpha, l1, l2, delta)


class ApplyProximalGradientDescentDynamicShapeFactory(MetaFactory):
    def __init__(self, var_np, alpha_np, l1_np, l2_np, delta_np, indices_np, loss=0.0001):
        super().__init__()
        self.var_np = var_np
        self.alpha_np = alpha_np
        self.l1_np = l1_np
        self.l2_np = l2_np
        self.delta_np = delta_np
        self.indices_np = indices_np
        self.loss = loss

        unique_indices, _ = tf.unique(self.indices_np)
        self.var_tf = tf.Variable(self.var_np)
        self.alpha_tf = tf.constant(self.alpha_np)
        self.l1_tf = tf.constant(self.l1_np)
        self.l2_tf = tf.constant(self.l2_np)
        self.delta_tf = tf.Variable(tf.gather(self.delta_np, unique_indices, 0),
                                    validate_shape=False)

    def forward_mindspore_impl(self):
        ms_net = ApplyProximalGradientDescentDynamicShapeNetMS(Tensor(self.var_np))
        out_ms = ms_net(Tensor(self.delta_np),
                        Tensor(self.alpha_np),
                        Tensor(self.l1_np),
                        Tensor(self.l2_np),
                        Tensor(self.indices_np))
        return out_ms

    def forward_tensorflow_impl(self):
        out = tf.raw_ops.ApplyProximalGradientDescent(var=self.var_tf,
                                                      alpha=self.alpha_tf,
                                                      l1=self.l1_tf,
                                                      l2=self.l2_tf,
                                                      delta=self.delta_tf,
                                                      use_locking=False)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(out)
        return out_tf

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_ms = self.forward_mindspore_impl()
        allclose_nparray(out_tf, out_ms.asnumpy(), self.loss, self.loss)


'''
TEST_SUMMARY: test ApplyProximalGradientDescent with dynamic shape input, dtype=float32, 3d
要求输入的var与delta的shape相同，且tensorflow仅支持了该算子的float32类型参数.
为了保证动态shape结果与静态shape一致，动态shape的indices参数为0~n-1的整数，n为动态shape第0维的维数
PreCondition:
    1. install mindspore whl
    2. set the env variable to specify the Ascend backend and mode
Test Steps:
    1. execute test cases using pytest
Expected Result:
    1. The test case is successfully executed.
'''


def test_dynamic_shape_applyproximalgradientdescent_big_shape_float32():
    var_np = np.random.randn(128, 128, 32).astype(np.float32)
    alpha_np = np.random.randn(1).astype(np.float32)[0]
    l1_np = np.random.randn(1).astype(np.float32)[0]
    l2_np = np.random.randn(1).astype(np.float32)[0]
    delta_np = np.random.randn(128, 128, 32).astype(np.float32)
    indices_np = np.array([i for i in range(0, 128)]).astype(np.int32)
    fact = ApplyProximalGradientDescentDynamicShapeFactory(var_np,
                                                           alpha_np,
                                                           l1_np,
                                                           l2_np,
                                                           delta_np,
                                                           indices_np)
