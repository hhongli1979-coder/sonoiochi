from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
import numpy as np
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from mindspore.common.dtype import pytype_to_dtype


@wrap_op
class ApplyAdagradV2(Cell):
    def __init__(self, var_shape, accum_shape, var_dtype, accum_dtype, epsilon, update_slots=True):
        super().__init__()
        self.op = op.ApplyAdagradV2(epsilon, update_slots)
        self.vardata = Parameter(initializer(1, var_shape, var_dtype), name="var")
        self.accumdata = Parameter(initializer(1, accum_shape, accum_dtype), name="accum")

    def construct(self, lr, grad):
        return self.op(self.vardata, self.accumdata, lr, grad)


class ApplyAdagradV2Factory(OpsFactory):
    def __init__(self, var_shape, accum_shape, grad_shape, lr, epsilon, update_slots=True,
                 dtype1=np.float32, dtype2=np.float32, dtype3=np.float32, dtype4=np.float32,
                 flag=False):
        super().__init__(dtype=dtype1)
        self.var_shape = var_shape
        self.accum_shape = accum_shape
        self.grad_shape = grad_shape
        self.var_dtype = pytype_to_dtype(dtype1)
        self.accum_dtype = pytype_to_dtype(dtype2)
        self.grad_dtype = pytype_to_dtype(dtype3)
        self.lr_dtype = pytype_to_dtype(dtype4)
        self.var_np = np.ones(var_shape).astype(dtype1)
        self.accum_np = np.random.randint(1, 3, size=accum_shape).astype(dtype2) * 0.1
        self.grad_np = np.random.randint(1, 3, size=grad_shape).astype(dtype3) * 0.1
        self.update_slots = update_slots
        self.flag = flag
        self.lr_tf = lr
        if self.flag:
            self.lr_me = lr
        else:
            self.lr_me = Tensor([lr], self.lr_dtype)
        self.epsilon = epsilon

    def forward_mindspore_impl(self):
        grad_me = Tensor(self.grad_np, self.grad_dtype)
        net = ApplyAdagradV2(self.var_shape, self.accum_shape, self.var_dtype, self.accum_dtype,
                             epsilon=self.epsilon, update_slots=self.update_slots)
        out = net(self.lr_me, grad_me)
        return out[0].asnumpy()

    def forward_tensorflow_impl(self):
        var = tf.Variable(self.var_np)
        accum = tf.Variable(self.accum_np)
        grad = tf.constant(self.grad_np)
        op = tf.raw_ops.ApplyAdagradV2(var=var, accum=accum, grad=grad, lr=self.lr_tf,
                                       epsilon=self.epsilon, use_locking=False,
                                       update_slots=self.update_slots)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out = sess.run(op)
        return out

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf, out_me, self.loss, self.loss)
