import torch
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
import numpy as np


class Ceil(Cell):
    def __init__(self):
        super().__init__()
        self.Ceil = op.Ceil()

    def construct(self, input):
        return self.Ceil(input)


class CeilFactory(OpsFactory):
    def __init__(self, input_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype)
        self.out_grad_np = np.random.randn(*input_shape).astype(dtype)

    def forward_mindspore_impl(self):
        input = Tensor(self.input_np)
        net = Ceil()
        out = net(input)
        return out.asnumpy()

    def forward_pytorch_impl(self):
        input = torch.from_numpy(self.input_np.astype(np.float32))
        out = torch.ceil(input)
        if self.dtype != np.float32:
            return out.numpy().astype(self.dtype)
        else:
            return out.numpy()

    def grad_mindspore_impl(self):
        input = Tensor(self.input_np)
        out_grad = Tensor(self.out_grad_np)
        net = Ceil()
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(input, out_grad)
        return input_grad.asnumpy()

    def grad_pytorch_impl(self):
        input = torch.from_numpy(self.input_np.copy().astype(np.float32))
        input.requires_grad = True
        output_grad = torch.from_numpy(self.out_grad_np.copy().astype(np.float32))
        out = torch.ceil(input)
        out.backward(gradient=output_grad)
        if self.dtype != np.float32:
            return input.grad.detach().numpy().astype(self.dtype)
        else:
            return input.grad.detach().numpy()

    def forward_cmp(self):
        out_pytorch = self.forward_pytorch_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss, equal_nan=True)

    def grad_cmp(self):
        input_grad_pytorch = self.grad_pytorch_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_pytorch, input_grad_mindspore, self.loss, self.loss,
                         equal_nan=True)
