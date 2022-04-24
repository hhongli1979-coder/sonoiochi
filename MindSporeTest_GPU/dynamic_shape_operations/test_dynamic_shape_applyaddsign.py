from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore import Tensor
from mindspore import Parameter
import numpy as np
import tensorflow as tf
from ..share.meta import MetaFactory
from ..share.utils import allclose_nparray


class ApplyAddSignDynamicShapeNetMS(Cell):
    def __init__(self, var, m, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.apply_add_sign = P.ApplyAddSign()
        self.axis = axis
        self.var = Parameter(var, name="var")
        self.m = Parameter(m, name="m")

    def construct(self, grad, indices, lr, alpha, sign_decay, beta):
        unique_indices, _ = self.unique(indices)
        grad = self.gather(grad, unique_indices, self.axis)
        return self.apply_add_sign(self.var, self.m, lr, alpha, sign_decay, beta, grad)


class ApplyAddSignDynamicShapeFactory(MetaFactory):
    def __init__(self, var_np, m_np, lr_np, alpha_np, sign_decay_np, beta_np, grad_np, indices_np,
                 loss=0.0001):
        super().__init__()
        self.var_np = var_np
        self.m_np = m_np
        self.lr_np = lr_np
        self.alpha_np = alpha_np
        self.sign_decay_np = sign_decay_np
        self.beta_np = beta_np
        self.grad_np = grad_np
        self.output_grad_np = None
        self.indices_np = indices_np
        self.loss = loss

    def forward_tensorflow_impl(self):
        unique_indices, _ = tf.unique(self.indices_np)
        var_tf = tf.Variable(self.var_np, validate_shape=False)
        m_tf = tf.Variable(self.m_np, validate_shape=False)
        lr_tf = tf.constant(self.lr_np)
        alpha_tf = tf.constant(self.alpha_np)
        sign_decay_tf = tf.constant(self.sign_decay_np)
        beta_tf = tf.constant(self.beta_np)
        grad_tf = tf.gather(self.grad_np, unique_indices, 0)

        out = tf.raw_ops.ApplyAddSign(var=var_tf, m=m_tf, lr=lr_tf, alpha=alpha_tf,
                                      sign_decay=sign_decay_tf, beta=beta_tf, grad=grad_tf)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(out)
        return out_tf

    def forward_mindspore_impl(self):
        ms_net = ApplyAddSignDynamicShapeNetMS(Tensor(self.var_np), Tensor(self.m_np))
        out_ms = ms_net(Tensor(self.grad_np), Tensor(self.indices_np), Tensor(self.lr_np),
                        Tensor(self.alpha_np), Tensor(self.sign_decay_np), Tensor(self.beta_np))
        return out_ms[0].asnumpy()

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_ms = self.forward_mindspore_impl()
        allclose_nparray(out_tf, out_ms, self.loss, self.loss)


'''
TEST_SUMMARY: test apply_add_sign with dynamic shape input, dtype=float16, 1d
PreCondition:
    1. install mindspore whl
    2. set the env variable to specify the Ascend backend and mode
Test Steps:
    1. execute test cases using pytest
    2.indices_np不使用随机值，如：indices_np = np.random.randint(0, 8, size=8)
Expected Result:
    1. indices_np使用固定值：因为 var 和 grad 要求一致
    2. 测试用例执行成功
'''


def test_dynamic_shape_applyaddsign_1d_float16():
    var_np = np.random.randn(8).astype(np.float16)
    m_np = np.random.randn(8).astype(np.float16)
    lr_np = np.random.randn(1).astype(np.float16)[0]
    alpha_np = np.random.randn(1).astype(np.float16)[0]
    sign_decay_np = np.random.randn(1).astype(np.float16)[0]
    beta_np = np.random.randn(1).astype(np.float16)[0]
    grad_np = np.random.randn(8).astype(np.float16)
    indices_np = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    fact = ApplyAddSignDynamicShapeFactory(var_np, m_np, lr_np, alpha_np, sign_decay_np, beta_np,
                                           grad_np, indices_np)
    fact.forward_cmp()


