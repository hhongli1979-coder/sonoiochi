import torch
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
import numpy as np


@wrap_op
class Sign(Cell):
    def __init__(self):
        super().__init__()
        self.sign = op.Sign()

    def construct(self, input):
        return self.sign(input)


class SignFactory(OpsFactory):
    def __init__(self, input_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype)
        self.out_grad_np = np.random.randn(*input_shape).astype(dtype)
        self.dtype = dtype

    def forward_mindspore_impl(self):
        input = Tensor(self.input_np)
        net = Sign()
        out = net(input)
        return out.asnumpy()

    def forward_pytorch_impl(self):
        input = torch.from_numpy(self.input_np.copy().astype(np.float32))
        out = torch.sign(input)
        return out.numpy().astype(self.dtype)

    def grad_mindspore_impl(self):
        input = Tensor(self.input_np)
        out_grad = Tensor(self.out_grad_np)
        net = Sign()
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(input, out_grad)
        return input_grad.asnumpy()

    def grad_pytorch_impl(self):
        input = torch.from_numpy(self.input_np.copy().astype(np.float32))
        input.requires_grad = True
        output_grad = torch.from_numpy(self.out_grad_np.copy())
        out = torch.sign(input)
        out.backward(gradient=output_grad)
        return input.grad.numpy().astype(self.dtype)

    def forward_cmp(self):
        out_pytorch = self.forward_pytorch_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_pytorch = self.grad_pytorch_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_pytorch, input_grad_mindspore, self.loss, self.loss)
