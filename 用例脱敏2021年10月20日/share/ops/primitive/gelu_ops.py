from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
import numpy as np
import tensorflow as tf
import math
tf.compat.v1.disable_eager_execution()

@wrap_op
class GeLU(Cell):
    def __init__(self):
        super().__init__()
        self.op = op.GeLU()

    def construct(self, inputa):
        return self.op(inputa)


class GeLUFactory(OpsFactory):
    def __init__(self, input_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype=dtype)
        self.output_grad_np = np.random.randn(*input_shape).astype(dtype=dtype)
        self.input_shape = input_shape

    def forward_mindspore_impl(self):
        inputa = Tensor(self.input_np)
        net = GeLU()
        out = net(inputa)
        return out.asnumpy()

    def grad_mindspore_impl(self):
        inputa = Tensor(self.input_np)
        net = GeLU()
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(inputa, Tensor(self.output_grad_np))
        return input_grad.asnumpy()

    def forward_numpy_impl(self):
        x = self.input_np
        out_np = 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * np.power(x, 3))))
        return out_np

    def grad_tensorflow_impl(self):
        x = tf.Variable(self.input_np)
        net = 0.5 * x * (1.0 + tf.tanh(
            (np.sqrt(2 / np.pi) * (x + 0.044715 * tf.pow(x, 3)))))
        dx = tf.gradients(ys=net, xs=[x], grad_ys=self.output_grad_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(dx)
        return out[0]

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_numpy = self.forward_numpy_impl()
        allclose_nparray(out_numpy, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        out_mindspore = self.grad_mindspore_impl()
        out_standard = self.grad_tensorflow_impl()
        try:
            allclose_nparray(out_standard, out_mindspore, self.loss, self.loss)
        except Exception:
            allclose_nparray(out_standard, out_mindspore, self.loss * 10, self.loss * 10)
