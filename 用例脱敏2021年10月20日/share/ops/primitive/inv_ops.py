import tensorflow as tf
import numpy as np
from mindspore import Tensor
from mindspore.nn import Cell
from tensorflow.python.ops import gen_math_ops
from mindspore.ops import operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...utils import tensor_to_numpy
from ...meta import OpsFactory
from ...grad import GradOfFirstInput


@wrap_op
class Inv(Cell):
    def __init__(self):
        super().__init__()
        self.inv = op.Inv()

    def construct(self, input_x):
        return self.inv(input_x)


class InvFactory(OpsFactory):
    def __init__(self, input_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype)
        self.output_grad_np = np.random.randn(*input_shape).astype(dtype)

    def forward_mindspore_impl(self):
        input_me = Tensor(self.input_np)
        net = Inv()
        out = net(input_me)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        input_tf = tf.Variable(self.input_np.astype(self.dtype))
        out = gen_math_ops.inv(input_tf)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(out)
        return out_tf

    def grad_mindspore_impl(self):
        input_me = Tensor(self.input_np.copy())
        output_grad_tensor = Tensor(self.output_grad_np)
        net = Inv()
        grad_net = GradOfFirstInput(net)
        input_grad = grad_net(input_me, output_grad_tensor)
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        graph = tf.Graph()
        with graph.as_default():
            input_tf = tf.Variable(self.input_np, trainable=True)
            out = gen_math_ops.inv(input_tf)
            dx = tf.gradients(ys=out, xs=tf.compat.v1.trainable_variables(), grad_ys=self.output_grad_np)
            with tf.compat.v1.Session() as sess:
                sess.run(tf.compat.v1.global_variables_initializer())
                out_tf = sess.run(dx)
            return out_tf[0]

    def forward_cmp(self):
        out_tensorflow = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_tensorflow, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        out_grad_tensorflow = self.grad_tensorflow_impl()
        out_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(out_grad_tensorflow, out_grad_mindspore, self.loss, self.loss)


class InvMock(InvFactory):
    def __init__(self, inputs=None, grads=None):
        input_x = tensor_to_numpy(inputs[0])
        input_shape = input_x.shape
        InvFactory.__init__(self, input_shape, dtype=np.float32)
        self.input_np = input_x
        if grads is not None:
            self.output_grad_np = grads[0]
