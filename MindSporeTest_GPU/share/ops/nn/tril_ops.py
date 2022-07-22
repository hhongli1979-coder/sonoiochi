import numpy as np
import mindspore.nn as nn
from mindspore.nn import Cell
from mindspore import Tensor
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
import torch


class Tril(Cell):
    def __init__(self, input_k):
        super().__init__()
        self.input_k = input_k
        self.tril = nn.Tril()

    def construct(self, input_x):
        return self.tril(input_x, self.input_k)


class TrilFactory(OpsFactory):
    def __init__(self, input_shape, input_k, dtype=np.float16):
        super().__init__(dtype=dtype)
        self.input_x_np = np.random.randn(*input_shape).astype(dtype)
        self.input_k = input_k
        self.out_grad_np = None

    def forward_mindspore_impl(self):
        input_x = Tensor(self.input_x_np)
        net = Tril(self.input_k)
        out = net(input_x)
        return out.asnumpy()

    def forward_numpy_impl(self):
        out = np.tril(self.input_x_np, self.input_k)
        return out

    def grad_mindspore_impl(self):
        self.out_grad_np = self.forward_mindspore_impl()
        out_grad = Tensor(self.out_grad_np)
        input_x = Tensor(self.input_x_np)
        net = Tril(self.input_k)
        net_grad = GradOfFirstInput(net)
        net_grad.set_train()
        input_grad = net_grad(input_x, out_grad)
        return input_grad.asnumpy()

    def grad_pytorch_impl(self):
        input_x = torch.from_numpy(self.input_x_np.copy().astype(np.float32))
        input_x.requires_grad = True
        out_grad = torch.from_numpy(self.out_grad_np.copy().astype(np.float32))
        out = torch.tril(input_x, self.input_k)
        out.backward(gradient=out_grad)
        return input_x.grad.numpy().astype(self.dtype)

    def forward_cmp(self):
        out_numpy = self.forward_numpy_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_mindspore, out_numpy, 0, 0)

    def grad_cmp(self):
        input_grad_mindspore = self.grad_mindspore_impl()
        input_grad_pytorch = self.grad_pytorch_impl()
        allclose_nparray(input_grad_pytorch, input_grad_mindspore, self.loss, self.loss)
