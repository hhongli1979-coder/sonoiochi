from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore import Tensor
from mindspore import Parameter
import tensorflow as tf
import numpy as np
from ..share.meta import MetaFactory
from ..share.utils import allclose_nparray


class ApplyAdaMaxDynamicShapeNetMS(Cell):
    def __init__(self, var, m, v, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.applyadamax = P.ApplyAdaMax()
        self.axis = axis
        self.var = Parameter(var, name="var")
        self.m = Parameter(m, name="m")
        self.v = Parameter(v, name="v")

    def construct(self, beta1_power, lr, beta1, beta2, epsilon, grad, indices):
        unique_indices, _ = self.unique(indices)
        grad = self.gather(grad, unique_indices, self.axis)
        return self.applyadamax(self.var, self.m, self.v, beta1_power, lr, beta1, beta2, epsilon,
                                grad)


class ApplyAdaMaxDynamicShapeFactory(MetaFactory):
    def __init__(self, input_var_np, input_m_np, input_v_np, input_beta1_power_np, input_lr_np,
                 input_beta1_np,
                 input_beta2_np, input_epsilon_np, input_grad_np, indices_np, loss=0.0001):
        super().__init__()
        self.input_var_np = input_var_np
        self.input_m_np = input_m_np
        self.input_v_np = input_v_np
        self.input_beta1_power_np = input_beta1_power_np
        self.input_lr_np = input_lr_np
        self.input_beta1_np = input_beta1_np
        self.input_beta2_np = input_beta2_np
        self.input_epsilon_np = input_epsilon_np
        self.input_grad_np = input_grad_np
        self.indices_np = indices_np
        self.output_grad_np = None
        self.loss = loss

    def forward_tensorflow_impl(self):
        unique_indices, _ = tf.unique(self.indices_np)
        var_tf = tf.Variable(self.input_var_np, validate_shape=False)
        m_tf = tf.Variable(self.input_m_np, validate_shape=False)
        v_tf = tf.Variable(self.input_v_np, validate_shape=False)
        grad_tf = tf.gather(self.input_grad_np, unique_indices, 0)
        beta1_power_tf = tf.constant(self.input_beta1_power_np)
        lr_tf = tf.constant(self.input_lr_np)
        beta1_tf = tf.constant(self.input_beta1_np)
        beta2_tf = tf.constant(self.input_beta2_np)
        epsilon_tf = tf.constant(self.input_epsilon_np)
        out = tf.raw_ops.ApplyAdaMax(var=var_tf, m=m_tf, v=v_tf, beta1_power=beta1_power_tf,
                                     lr=lr_tf, beta1=beta1_tf, beta2=beta2_tf,
                                     epsilon=epsilon_tf, grad=grad_tf, use_locking=False)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(out)
        return out_tf

    def forward_mindspore_impl(self):
        ms_net = ApplyAdaMaxDynamicShapeNetMS(Tensor(self.input_var_np), Tensor(self.input_m_np),
                                              Tensor(self.input_v_np),
                                              )
        out_ms = ms_net(Tensor(self.input_beta1_power_np), Tensor(self.input_lr_np),
                        Tensor(self.input_beta1_np), Tensor(self.input_beta2_np),
                        Tensor(self.input_epsilon_np), Tensor(self.input_grad_np),
                        Tensor(self.indices_np))
        return out_ms[0]

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_ms = self.forward_mindspore_impl()
        allclose_nparray(out_tf, out_ms.asnumpy(), self.loss, self.loss)


'''
TEST_SUMMARY: test ApplyAdaMax with dynamic shape input, dtype=float32, 6d


PreCondition:
1. install mindspore whl
2. set env variables to specify the backend and mode
Test Steps:
1. create a net which contains Unique,Gather,ApplyAdaMax 
2. Use np.float32 mark the Network using float32 data to train
3. then use interface ApplyAdaMaxDynamicShapeFactory to create a train network 
    and set loss=0.0001
4. give the network input data: the type of input is float

Expected Result:
1. the network train return ok
2. this test case passes

'''


def test_dynamic_shape_applyadamax_6d_float32():
    var_np = np.random.randn(2, 2, 2, 2, 2, 2).astype(np.float32)
    m_np = np.random.randn(2, 2, 2, 2, 2, 2).astype(np.float32)
    v_np = np.random.randn(2, 2, 2, 2, 2, 2).astype(np.float32)
    beta1_power_np = np.random.randn(1).astype(np.float32)[0]
    lr_np = np.random.randn(1).astype(np.float32)[0]
    beta1_np = np.random.randn(1).astype(np.float32)[0]
    beta2_np = np.random.randn(1).astype(np.float32)[0]
    epsilon_np = np.random.randn(1).astype(np.float32)[0]
    grad_np = np.random.randn(2, 2, 2, 2, 2, 2).astype(np.float32)
    indices_np = np.array([0, 1])

    fact = ApplyAdaMaxDynamicShapeFactory(var_np, m_np, v_np, beta1_power_np, lr_np, beta1_np,
                                          beta2_np, epsilon_np, grad_np, indices_np)
    fact.forward_cmp()


