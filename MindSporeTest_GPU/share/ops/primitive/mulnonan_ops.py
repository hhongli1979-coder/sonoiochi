import numpy as np
import tensorflow as tf
from mindspore.common import dtype_to_nptype
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...meta import OpsFactory
from ...grad import GradOfAllInputs


class MulNoNan(Cell):
    def __init__(self):
        super().__init__()
        self.mul_no_nan = op.MulNoNan()

    def construct(self, input_x, input_y):
        return self.mul_no_nan(input_x, input_y)


class MulNoNanMock(OpsFactory):
    def __init__(self, inputs=None, grads=None):
        self.input_x = inputs[0]
        self.input_y = inputs[1]
        self.ms_type = self.input_x.dtype
        self.dtype1 = dtype_to_nptype(self.ms_type)
        self.dtype2 = dtype_to_nptype(self.input_y.dtype)
        if np.issubdtype(self.dtype1, np.floating) and np.issubdtype(self.dtype2, np.integer):
            self.dtype = self.dtype1
        elif np.issubdtype(self.dtype1, np.integer) and np.issubdtype(self.dtype2, np.floating):
            self.dtype = self.dtype2
        else:
            self.dtype = self.dtype1 if np.dtype(self.dtype1) > np.dtype(
                self.dtype2) else self.dtype2
        super().__init__(dtype=self.dtype)
        self.inputx_np = self.input_x.asnumpy()
        self.inputy_np = self.input_y.asnumpy()

        if grads is None or len(grads) == 0:
            self.output_grad_np = None
        else:
            self.output_grad_np = grads[0].asnumpy()

    def forward_mindspore_impl(self):
        net = MulNoNan()
        out = net(self.input_x, self.input_y)
        return out.asnumpy().astype(self.dtype)

    def forward_tensorflow_impl(self):
        input_tf_x = tf.Variable(self.inputx_np.astype(np.float32))
        input_tf_y = tf.Variable(self.inputy_np.astype(np.float32))
        ops = tf.math.multiply_no_nan(input_tf_x, input_tf_y)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(ops)
        return out.astype(self.dtype)

    def grad_mindspore_impl(self):
        if self.output_grad_np is None:
            self.output_grad_np = self.forward_mindspore_impl()
        output_grad = Tensor(self.output_grad_np)
        net = MulNoNan()
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        input_grad = grad_net(self.input_x, self.input_y, output_grad)
        return input_grad[0].asnumpy().astype(self.dtype1), input_grad[1].asnumpy().astype(
            self.dtype2)

    def grad_tensorflow_impl(self):
        if self.output_grad_np is None:
            self.output_grad_np = self.forward_tensorflow_impl()
        input_x = tf.Variable(self.inputx_np.astype(np.float32))
        input_y = tf.Variable(self.inputy_np.astype(np.float32))
        net = tf.math.multiply_no_nan(input_x, input_y)
        grad_net = tf.gradients(net, [input_x, input_y],
                                grad_ys=self.output_grad_np.astype(np.float32))
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(grad_net)
        return out_tf[0].astype(self.dtype1), out_tf[1].astype(self.dtype2)

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf, out_me, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_tensorflow = self.grad_tensorflow_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_tensorflow[0], input_grad_mindspore[0], self.loss, self.loss)
        allclose_nparray(input_grad_tensorflow[1], input_grad_mindspore[1], self.loss, self.loss)

