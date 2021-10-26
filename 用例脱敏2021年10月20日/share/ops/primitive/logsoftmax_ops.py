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
class LogSoftmax(Cell):
    def __init__(self, axis):
        super().__init__()
        self.op = op.LogSoftmax(axis)

    def construct(self, input):
        return self.op(input)


class LogSoftmaxFactory(OpsFactory):
    def __init__(self, input_shape, axis, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype=dtype)
        self.axis = axis
        self.output_grad_np = np.random.randn(*input_shape).astype(dtype=dtype)

    def forward_mindspore_impl(self):
        input = Tensor(self.input_np)
        net = LogSoftmax(self.axis)
        out = net(input)
        return out.asnumpy()

    def forward_pytorch_impl(self):
        input = torch.from_numpy(self.input_np.astype(np.float32))
        net = torch.nn.LogSoftmax(dim=self.axis)
        out = net(input)
        return out.numpy().astype(self.dtype)

    def grad_mindspore_impl(self):
        input = Tensor(self.input_np)
        output_grad = Tensor(self.output_grad_np)
        net = LogSoftmax(self.axis)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(input, output_grad)
        return input_grad.asnumpy()

    def grad_pytorch_impl(self):
        input = torch.from_numpy(self.input_np.astype(np.float32))
        output_grad = torch.from_numpy(self.output_grad_np.astype(np.float32))
        input.requires_grad = True
        net = torch.nn.LogSoftmax(dim=self.axis)
        out = net(input)
        out.backward(gradient=output_grad)
        return input.grad.numpy().astype(self.dtype)

    def forward_cmp(self):
        out_standard = self.forward_pytorch_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_standard[0], out_mindspore[0], self.loss, self.loss)

    def grad_cmp(self):
        input_grad_pytorch = self.grad_pytorch_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_pytorch, input_grad_mindspore, self.loss, self.loss)
