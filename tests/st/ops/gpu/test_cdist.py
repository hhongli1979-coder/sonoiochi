import numpy as np
import torch
from mindspore.ops.operations import nn_ops as P
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
from ...meta import OpsFactory
from ...utils import allclose_nparray
from ...grad import GradOfAllInputs


class Cdist(Cell):
    def __init__(self, p=2.0):
        super().__init__()
        self.cdist = P.Cdist(p=p)

    def construct(self, x, y):
        return self.cdist(x, y)


class CdistFactory(OpsFactory):
    def __init__(self, x=None, y=None, p=2.0, grads=None):
        self.x_ms = x
        self.y_ms = y
        self.p = p
        self.loss = 0

        if grads is None or len(grads) == 0:
            self.output_grad_np = None
        else:
            self.output_grad_np = grads[0].asnumpy()

    def forward_mindspore_impl(self):
        net = Cdist(p=self.p)
        out = net(self.x_ms, self.y_ms)

        return out.asnumpy()

    def forward_pytorch_impl(self):
        x_np = self.x_ms.asnumpy()
        y_np = self.y_ms.asnumpy()
        x_torch = torch.tensor(x_np)
        y_torch = torch.tensor(y_np)
        out_torch = torch.cdist(x_torch, y_torch, p=self.p)

        return out_torch.numpy()

    def grad_mindspore_impl(self):
        if self.output_grad_np is None:
            self.output_grad_np = self.forward_pytorch_impl()
        net = Cdist(p=self.p)
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        input_grad = grad_net(self.x_ms, self.y_msm, Tensor(self.output_grad_np))

        return input_grad[0].asnumpy(), input_grad[1].asnumpy()

    def grad_pytorch_impl(self):
        if self.output_grad_np is None:
            self.output_grad_np = self.forward_pytorch_impl()
        x_np = self.x_ms.asnumpy()
        y_np = self.y_ms.asnumpy()
        x_torch = torch.tensor(x_np, requires_grad=True)
        y_torch = torch.tensor(y_np, requires_grad=True)
        grad_torch = torch.tensor(self.output_grad_np)
        out_torch = torch.cdist(x_torch, y_torch, p=self.p)

        out_torch.backward(grad_torch)
        dx = x_torch.grad
        dy = y_torch.grad
        return dx.numpy(), dy.numpy()

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_torch = self.forward_pytorch_impl()
        allclose_nparray(out_torch, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_mindspore = self.grad_mindspore_impl()
        input_grad_torch = self.grad_pytorch_impl()
        allclose_nparray(input_grad_torch[0], input_grad_mindspore[0], self.loss, self.loss)
        allclose_nparray(input_grad_torch[1], input_grad_mindspore[1], self.loss, self.loss)