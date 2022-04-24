import torch
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...meta import OpsFactory
from ...grad import GradOfAllInputs
import numpy as np


class Sinh(Cell):
    def __init__(self):
        super().__init__()
        self.sinh = op.Sinh()

    def construct(self, intput_x):
        return self.sinh(intput_x)


class SinhFactory(OpsFactory):
    def __init__(self, intput_x_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.intput_x_np = np.random.randn(*intput_x_shape).astype(dtype)
        self.out_grad_np = np.random.randn(*intput_x_shape).astype(dtype)

    def forward_mindspore_impl(self):
        intput_x_me = Tensor(self.intput_x_np)
        net = Sinh()
        out = net(intput_x_me)
        return out.asnumpy()

    def forward_pytorch_impl(self):
        intput_x_torch = torch.from_numpy(self.intput_x_np.astype(np.float32).copy())
        out = torch.sinh(intput_x_torch)
        if self.dtype != np.float32:
            return out.numpy().astype(self.dtype)
        else:
            return out.numpy()

    def grad_mindspore_impl(self):
        intput_x_me = Tensor(self.intput_x_np)
        out_grad = Tensor(self.out_grad_np)
        net = Sinh()
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        input_grad = grad_net(intput_x_me, out_grad)
        return input_grad[0].asnumpy()

    def grad_pytorch_impl(self):
        output_grad = torch.from_numpy(self.intput_x_np.copy().astype(np.float32))
        output_grad.requires_grad = True
        intput_x_torch = torch.from_numpy(self.out_grad_np.copy())
        out = torch.sinh(output_grad)
        out.backward(gradient=intput_x_torch)
        if self.dtype != np.float32:
            return output_grad.grad.numpy().astype(self.dtype)
        else:
            return output_grad.grad.numpy()

    def forward_cmp(self):
        out_pytorch = self.forward_pytorch_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss, equal_nan=True)

    def grad_cmp(self):
        intput_x_grad_pytorch = self.grad_pytorch_impl()
        intput_x_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(intput_x_grad_pytorch, intput_x_grad_mindspore, self.loss, self.loss,
                         equal_nan=True)
