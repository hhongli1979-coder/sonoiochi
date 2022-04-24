import numpy as np
import tensorflow as tf
from mindspore.ops import operations as P
from mindspore.nn import Cell
from mindspore.common import dtype_to_nptype
from ...meta import OpsFactory
from ...utils import allclose_nparray


class ApplyAdagradDANet(Cell):
    def __init__(self, init_var, init_gradient_accumulator, init_gradient_squared_accumulator,
                 use_locking=False):
        super().__init__()
        self.apply_adagrad_d_a = P.ApplyAdagradDA(use_locking)
        self.var = init_var
        self.gradient_accumulator = init_gradient_accumulator
        self.gradient_squared_accumulator = init_gradient_squared_accumulator

    def construct(self, grad, lr, l1, l2, global_step):
        out = self.apply_adagrad_d_a(self.var, self.gradient_accumulator,
                                     self.gradient_squared_accumulator, grad, lr, l1, l2,
                                     global_step)
        return out


class ApplyAdagradDAMock(OpsFactory):
    def __init__(self, attributes={'use_locking': False}, inputs=None):
        self.ms_type = inputs[0].dtype
        super().__init__(dtype=dtype_to_nptype(self.ms_type))
        self.use_locking = attributes.get('use_locking', False)

        self.var = inputs[0]
        self.gradient_accumulator = inputs[1]
        self.gradient_squared_accumulator = inputs[2]
        self.grad = inputs[3]
        self.lr = inputs[4]
        self.l1 = inputs[5]
        self.l2 = inputs[6]
        self.global_step = inputs[7]

        self.var_np = tf.Variable(inputs[0].asnumpy().astype(np.float32))
        self.gradient_accumulator_np = tf.Variable(inputs[1].asnumpy().astype(np.float32))
        self.gradient_squared_accumulator_np = tf.Variable(
            inputs[2].asnumpy().astype(np.float32))
        self.grad_np = inputs[3].asnumpy().astype(np.float32)
        self.lr_np = tf.constant(inputs[4].asnumpy().astype(np.float32))
        self.l1_np = tf.constant(inputs[5].asnumpy().astype(np.float32))
        self.l2_np = tf.constant(inputs[6].asnumpy().astype(np.float32))
        self.global_step_np = tf.constant(inputs[7].asnumpy(), dtype=tf.int64)

    def forward_mindspore_impl(self):
        net = ApplyAdagradDANet(self.var, self.gradient_accumulator,
                                self.gradient_squared_accumulator, use_locking=self.use_locking)
        out = net(self.grad, self.lr, self.l1, self.l2, self.global_step)
        return out[0].asnumpy()

    def forward_tensorflow_impl(self):
        out = tf.raw_ops.ApplyAdagradDA(var=self.var_np,
                                        gradient_accumulator=self.gradient_accumulator_np,
                                        gradient_squared_accumulator=self.
                                        gradient_squared_accumulator_np,
                                        grad=self.grad_np,
                                        lr=self.lr_np,
                                        l1=self.l1_np,
                                        l2=self.l2_np,
                                        global_step=self.global_step_np,
                                        use_locking=self.use_locking,
                                        name=None)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(out)
        return out_tf

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        out_tf = out_tf.astype(out_mindspore.dtype)
        allclose_nparray(out_tf, out_mindspore, self.loss, self.loss)
