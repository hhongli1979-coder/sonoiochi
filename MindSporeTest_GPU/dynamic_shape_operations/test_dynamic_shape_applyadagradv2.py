import numpy as np
import tensorflow as tf
from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore import Parameter
from mindspore import Tensor
from mindspore.common import dtype as mstype
from ..share.meta import MetaFactory
from ..share.utils import allclose_nparray


class ApplyAdagradV2DynamicShapeNetMS(Cell):
    def __init__(self, var, accum, epsilon, update_slots=True, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.apply_adagrad_v2 = P.ApplyAdagradV2(epsilon, update_slots)
        self.axis = axis
        self.var = Parameter(var, name="var")
        self.accum = Parameter(accum, name="accum")

    def construct(self, input_grad, lr, indices):
        unique_indices, _ = self.unique(indices)
        grad = self.gather(input_grad, unique_indices, self.axis)
        return self.apply_adagrad_v2(self.var, self.accum, lr, grad)


class ApplyAdagradV2DynamicShapeFactory(MetaFactory):
    def __init__(self, var_np, accum_np, lr_np, grad_np,
                 epsilon, indices_np, update_slots=True, loss=0.0001):
        super().__init__()
        self.var_np = var_np
        self.accum_np = accum_np
        self.lr_np = lr_np
        self.grad_np = grad_np
        self.epsilon = epsilon
        self.update_slots = update_slots
        self.indices_np = indices_np
        self.loss = loss

    def forward_tensorflow_impl(self):
        unique_indices, _ = tf.unique(self.indices_np)
        var_tf = tf.Variable(tf.gather(self.var_np, unique_indices, 0), validate_shape=False)
        accum_tf = tf.Variable(tf.gather(self.accum_np, unique_indices, 0), validate_shape=False)
        lr_tf = tf.constant(self.lr_np.asnumpy())
        grad_tf = tf.Variable(tf.gather(self.grad_np, unique_indices, 0), validate_shape=False)
        epsilon_tf = tf.constant(self.epsilon, dtype=var_tf.dtype)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(tf.raw_ops.ApplyAdagradV2(var=var_tf, accum=accum_tf, lr=lr_tf,
                                                        grad=grad_tf, epsilon=epsilon_tf,
                                                        update_slots=self.update_slots))
        return out_tf

    def forward_mindspore_impl(self):
        ms_net = ApplyAdagradV2DynamicShapeNetMS(Tensor(self.var_np),
                                                 Tensor(self.accum_np), self.epsilon)
        out_ms = ms_net(Tensor(self.grad_np), Tensor(self.lr_np), Tensor(self.indices_np))
        return out_ms[0]

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_ms = self.forward_mindspore_impl()
        allclose_nparray(out_tf, out_ms.asnumpy(), self.loss, self.loss)


'''
TEST_SUMMARY: test applyadagradv2 with dynamic shape input, dtype=float16, 1d
'''


def test_dynamic_shape_apply_adagrad_v2_1d_float16():
    var_np = np.ones((1024,)).astype(np.float16)
    accum_np = np.random.randint(1, 9, size=(1024,)).astype(np.float16) * 0.1
    grad_np = np.random.randint(1, 9, size=(1024,)).astype(np.float16) * 0.1
    epsilon = 1e-6
    lr_np = Tensor(0.01, mstype.float16)
    indices_np = np.arange(1024).astype(np.int32)
    fact = ApplyAdagradV2DynamicShapeFactory(var_np, accum_np, lr_np, grad_np,
                                             epsilon, indices_np, loss=0.001)
    fact.forward_cmp()
