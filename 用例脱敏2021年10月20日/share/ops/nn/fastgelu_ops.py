import tensorflow as tf
import numpy as np
from mindspore import Tensor
import mindspore.nn as nn
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput


@wrap_op
class FastGeLU(nn.FastGelu):
    def __init__(self):
        super().__init__()


class FastGeLUFactory(OpsFactory):
    def __init__(self, input_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype)
        self.output_grad_np = np.random.randn(*input_shape).astype(dtype)

    def forward_mindspore_impl(self):
        input_data = Tensor(self.input_np)
        net = FastGeLU()
        out = net(input_data)
        return out.asnumpy()

    def forward_numpy_impl(self):
        x = self.input_np
        out = x / (1 + np.exp(-1.702 * np.abs(x))) * (np.exp(0.851 * (x - np.abs(x))))
        return out

    def grad_mindspore_impl(self):
        input_me = Tensor(self.input_np)
        output_grad = Tensor(self.output_grad_np)
        net = FastGeLU()
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(input_me, output_grad)
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        x = tf.Variable(self.input_np)
        net = x / (1 + tf.exp(-1.702 * tf.abs(x))) * (tf.exp(0.851 * (x - tf.abs(x))))
        dx = tf.gradients(ys=net, xs=[x], grad_ys=self.output_grad_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(dx)
        return out[0]

    def forward_cmp(self):
        out_numpy = self.forward_numpy_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_numpy, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_tf = self.grad_tensorflow_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_tf, input_grad_mindspore, self.loss, self.loss)
