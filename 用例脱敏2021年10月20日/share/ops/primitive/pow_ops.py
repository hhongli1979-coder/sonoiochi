import tensorflow as tf
import numpy as np
from mindspore.common.tensor import Tensor
from mindspore.ops import operations as op
from mindspore.nn import Cell
from ...utils import allclose_nparray
from ...utils import tensor_to_numpy
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput


@wrap_op
class Pow(Cell):
    def __init__(self, exp):
        super().__init__()
        self.pow = op.Pow()
        self.exp = exp

    def construct(self, input_ms):
        return self.pow(input_ms, self.exp)


class PowFactory(OpsFactory):
    def __init__(self, input_shape, exp, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.abs(np.random.randn(*input_shape).astype(self.dtype))
        self.exp = exp
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        input_ms = Tensor(self.input_np)
        net = Pow(self.exp)
        out = net(input_ms)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        if isinstance(self.exp, Tensor):
            exp_tf = self.exp.asnumpy()
        else:
            exp_tf = self.exp
        graph = tf.Graph()
        with graph.as_default():
            input_tf = tf.Variable(self.input_np)
            op_tf = tf.pow(input_tf, exp_tf)
            with tf.compat.v1.Session() as sess:
                sess.run(tf.compat.v1.global_variables_initializer())
                output = sess.run(op_tf)
        return output

    def grad_mindspore_impl(self):
        input_ms = Tensor(self.input_np)
        output_grad = Tensor(self.output_grad_np)
        net = Pow(self.exp)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(input_ms, output_grad)
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        self.output_grad_np = np.random.randn(*self.forward_tensorflow_impl().shape).astype(
            self.dtype)
        graph = tf.Graph()
        with graph.as_default():
            input_data = tf.Variable(self.input_np, trainable=True)
            out = tf.pow(input_data, self.exp)
            dx = tf.gradients(ys=out, xs=[input_data], grad_ys=self.output_grad_np)[0]
            init = tf.compat.v1.global_variables_initializer()
            with tf.compat.v1.Session() as sess:
                sess.run(init)
                out_tf = sess.run(dx)
        return out_tf

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_tf, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_tf = self.grad_tensorflow_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_tf, input_grad_mindspore, self.loss, self.loss)


class PowMock(PowFactory):
    def __init__(self, inputs=None, grads=None):
        input_x = inputs[0]
        input_y = inputs[1]
        if isinstance(input_x, Tensor):
            input_np = tensor_to_numpy(input_x)
        input_shape = input_np.shape
        dtype = input_np.dtype
        PowFactory.__init__(self, input_shape=input_shape, exp=input_y, dtype=dtype)
        self.input_np = input_np
        if grads is None or len(grads) == 0:
            self.output_grad_np = None
        else:
            self.output_grad_np = grads[0].asnumpy()
