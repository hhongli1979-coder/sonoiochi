import numpy as np
import torch
import torch.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.nn import Cell
from mindspore.common import dtype_to_nptype
from ...meta import OpsFactory
from ...utils import allclose_nparray
from ...grad import GradOfAllInputs


class MaskedFill(Cell):
    def __init__(self):
        super().__init__()
        self.masked_fill = P.MaskedFill()

    def construct(self, x, mask, value):
        return self.masked_fill(x, mask, value)


class MaskedFillPyTorch(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input_x, mask, value):
        return input_x.masked_fill(mask, value)


class MaskedFillMock(OpsFactory):
    def __init__(self, inputs=None, grads=None):
        self.ms_type = inputs[0].dtype
        super().__init__(dtype=dtype_to_nptype(self.ms_type))
        self.input_x = inputs[0]
        self.input_x_np = inputs[0].asnumpy()
        self.mask = inputs[1]
        self.mask_np = inputs[1].asnumpy()
        self.value = inputs[2]

        if isinstance(self.value, Tensor):
            self.value_np = inputs[2].asnumpy()

        if grads is None or len(grads) == 0:
            self.out_grad_np = None
        else:
            self.out_grad_np = grads[0].asnumpy()

    def forward_mindspore_impl(self):
        net = MaskedFill()
        out = net(self.input_x, self.mask, self.value)
        return out.asnumpy()

    def forward_pytorch_impl(self):
        net = MaskedFillPyTorch()
        input_torch = torch.from_numpy(self.input_x_np.astype(np.float32))
        mask = torch.from_numpy(self.mask_np.astype(np.bool_))
        if isinstance(self.value, Tensor):
            value = torch.from_numpy(self.value_np.astype(np.float32))
        else:
            value = self.value

        output = net(input_torch, mask, value)
        return output.detach().numpy().astype(self.dtype)

    def grad_mindspore_impl(self):
        if self.out_grad_np is None:
            self.out_grad_np = self.forward_pytorch_impl()
        net = MaskedFill()
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        out = grad_net(self.input_x, self.mask, self.value,
                       Tensor(self.out_grad_np))
        out_grad = []
        num = len(out)
        for i in range(0, num):
            out_grad.append(out[i].asnumpy())

        if isinstance(self.value, Tensor):
            return out_grad[0], out_grad[2]
        else:
            return out_grad[0]

    def grad_pytorch_impl(self):
        net = MaskedFillPyTorch()
        input_torch = torch.from_numpy(self.input_x_np.astype(np.float32))
        mask = torch.from_numpy(self.mask_np.astype(np.bool_))
        if isinstance(self.value, Tensor):
            value = torch.from_numpy(self.value_np.astype(np.float32))
            value.requires_grad = True
        else:
            value = self.value

        input_torch.requires_grad = True
        output = net(input_torch, mask, value)
        output_grad = torch.from_numpy(self.out_grad_np.astype(np.float32))
        output.backward(gradient=output_grad)
        if isinstance(self.value, Tensor):
            return input_torch.grad.numpy().astype(self.dtype), value.grad.numpy().astype(
                self.dtype)
        else:
            return input_torch.grad.numpy().astype(self.dtype)

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_pytorch = self.forward_pytorch_impl()
        allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        out_ms = self.grad_mindspore_impl()
        out_pt = self.grad_pytorch_impl()
        if isinstance(self.value, Tensor):
            allclose_nparray(out_pt[0], out_ms[0], self.loss, self.loss)
            allclose_nparray(out_pt[1], out_ms[1], self.loss, self.loss)
        else:
            allclose_nparray(out_pt, out_ms, self.loss, self.loss)
