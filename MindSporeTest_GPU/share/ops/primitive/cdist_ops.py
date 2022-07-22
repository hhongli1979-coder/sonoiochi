import numpy as np
from mindspore.common.tensor import Tensor
from mindspore.ops import operations as P
from mindspore.nn.cell import Cell
from mindspore.common import dtype_to_nptype
from ...meta import OpsFactory
from ...utils import allclose_nparray
from ...grad import GradOfFirstInput
import torch


class Cdist(Cell):
    def __init__(self, p=2.0):
        """Initialize Cdist"""
        super().__init__()
        self.cdist = P.Cdist(p)

    def construct(self, input_x, input_y):
        return self.cdist(input_x, input_y)


class CdistMock(OpsFactory):
    def __init__(self, attributes={'p': 2.0}, inputs=None, grads=None):
        self.ms_type = inputs[0].dtype
        super().__init__(dtype=dtype_to_nptype(self.ms_type))

        self.p = attributes.get('p', 2.0)
        self.input_x = inputs[0]
        self.input_x_np = inputs[0].asnumpy()
        self.input_y = inputs[1]
        self.input_y_np = inputs[1].asnumpy()

        if grads is None or len(grads) == 0:
            self.out_grad_np = None
        else:
            self.out_grad_np = grads[0].asnumpy()

    def forward_mindspore_impl(self):
        net = Cdist(p=self.p)
        out = net(self.input_x, self.input_y)
        return out.asnumpy()

    def forward_pytorch_impl(self):
        input_x = torch.from_numpy(self.input_x_np.astype(np.float32))
        input_y = torch.from_numpy(self.input_y_np.astype(np.float32))
        output = torch.cdist(input_x, input_y, p=self.p)
        return output.detach().numpy().astype(self.dtype)

    def forward_cmp(self):
        out_pytorch = self.forward_pytorch_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss)

    def grad_mindspore_impl(self):
        if self.out_grad_np is None:
            self.out_grad_np = self.forward_pytorch_impl()
        net = Cdist(p=self.p)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        out_grad = grad_net(self.input_x, self.input_y, Tensor(self.out_grad_np))
        return out_grad.asnumpy()

    def grad_pytorch_impl(self):
        if self.out_grad_np is None:
            self.out_grad_np = self.forward_pytorch_impl()
        input_x = torch.from_numpy(self.input_x_np.astype(np.float32))
        input_y = torch.from_numpy(self.input_y_np.astype(np.float32))
        input_x.requires_grad = True
        output = torch.cdist(input_x, input_y, p=self.p)
        output_grad = torch.from_numpy(self.out_grad_np.copy().astype(np.float32))
        output.backward(gradient=output_grad)
        return input_x.grad.numpy().astype(self.dtype)

    def grad_cmp(self):
        input_grad_mindspore = self.grad_mindspore_impl()
        input_grad_pytorch = self.grad_pytorch_impl()
        allclose_nparray(input_grad_pytorch, input_grad_mindspore, self.loss, self.loss)
