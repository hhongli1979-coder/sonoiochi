import tensorflow as tf
import torch
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...utils import tensor_to_numpy
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
import numpy as np


@wrap_op
class Tile(Cell):
    def __init__(self, mul):
        super().__init__()
        self.tile = op.Tile()
        self.mul = mul

    def construct(self, input_x):
        x = self.tile(input_x, self.mul)
        return x


class TileFactory(OpsFactory):
    def __init__(self, input_shape, output_shape, mul, dtype=np.float32):
        super().__init__(dtype=dtype)
        if input_shape == ():
            self.input_np = np.array(np.random.randn()).astype(dtype)
            self.input_ms = Tensor(self.input_np)
        else:
            self.input_np = np.random.randn(*input_shape).astype(dtype)
            self.input_ms = Tensor(self.input_np)
        self.output_grad_np = np.random.randn(*output_shape).astype(dtype)
        self.mul = mul

    def forward_mindspore_impl(self):
        input_ms = self.input_ms
        net = Tile(self.mul)
        net.set_train()
        out = net(input_ms)
        return out.asnumpy()

    def forward_pytorch_impl(self):
        input_pt = torch.from_numpy(self.input_np.astype(np.float32))
        out = input_pt.repeat(self.mul)
        if self.dtype != np.float32:
            return out.numpy().astype(self.dtype)
        else:
            return out.numpy()

    def grad_mindspore_impl(self):
        input_ms = self.input_ms
        output_grad = Tensor(self.output_grad_np)
        net = Tile(self.mul)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(input_ms, output_grad)
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        a_tf = tf.Variable(self.input_np, trainable=True)
        out = tf.tile(a_tf, self.mul)
        d = tf.gradients(ys=out, xs=a_tf, grad_ys=self.output_grad_np)
        with tf.compat.v1.Session() as sess:
            out_tf = sess.run(d)
        return out_tf

    def grad_pytorch_impl(self):
        input_pt = torch.from_numpy(self.input_np.copy().astype(np.float32))
        input_pt.requires_grad = True
        out = input_pt.repeat(self.mul)
        out_grad = torch.from_numpy(self.output_grad_np.copy().astype(np.float32))
        out.backward(gradient=out_grad)
        return input_pt.grad.numpy().astype(self.dtype)

    def forward_cmp(self):
        out_pytorch = self.forward_pytorch_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        if self.mul == ():
            input_grad_tf = self.grad_tensorflow_impl()
            input_grad_mindspore = self.grad_mindspore_impl()
            allclose_nparray(input_grad_tf, input_grad_mindspore, self.loss, self.loss)
        else:
            input_grad_pytorch = self.grad_pytorch_impl()
            input_grad_mindspore = self.grad_mindspore_impl()
            allclose_nparray(input_grad_pytorch, input_grad_mindspore, self.loss, self.loss)


class TileMock(TileFactory):
    def __init__(self, inputs=None, grads=None):
        input_x = inputs[0]
        input_np = tensor_to_numpy(inputs[0])
        input_mul = inputs[1]
        input_shape = input_np.shape
        input_type = input_np.dtype

        super().__init__(input_shape=input_shape, output_shape=input_shape, mul=input_mul,
                         dtype=input_type)
        self.input_np = input_np
        self.input_ms = input_x

        if grads is not None:
            self.output_grad_np = grads[0].asnumpy()
