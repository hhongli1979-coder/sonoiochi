import numpy as np
from mindspore.ops import operations as op
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
from mindspore.common import dtype_to_nptype
from ...meta import OpsFactory
from ...utils import allclose_nparray
from ...grad import GradOfFirstInput
import torch


class SeLU(Cell):
    def __init__(self):
        super().__init__()
        self.selu = op.SeLU()

    def construct(self, x):
        return self.selu(x)


class SeLUMock(OpsFactory):
    def __init__(self, inputs=None, grads=None):
        self.ms_type = inputs[0].dtype
        super().__init__(dtype=dtype_to_nptype(self.ms_type))

        self.input_x = inputs[0]
        self.input_x_np = inputs[0].asnumpy()

        if grads is None or len(grads) == 0:
            self.output_grad_np = None
        else:
            self.output_grad_np = grads[0].asnumpy()

    def forward_mindspore_impl(self):
        net = SeLU()
        net.set_train(True)
        out = net(self.input_x)
        return out.asnumpy()

    def forward_pytorch_impl(self):
        inputs = torch.from_numpy(self.input_x_np.astype(np.float32))
        torch_net = torch.nn.SELU()
        output = torch_net(inputs)
        output = output.detach().numpy().astype(self.dtype)
        return output

    def grad_mindspore_impl(self):
        if self.output_grad_np is None:
            self.output_grad_np = self.forward_mindspore_impl()
        out_grad = Tensor(self.output_grad_np)
        net = SeLU()
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(self.input_x, out_grad)
        return input_grad.asnumpy()

    def grad_pytorch_impl(self):
        inputs = torch.from_numpy(self.input_x_np.astype(np.float32))
        inputs.requires_grad = True
        net = torch.nn.SELU()
        output = net(inputs)
        output.backward(torch.from_numpy(self.output_grad_np.astype(np.float32)))
        return inputs.grad.numpy().astype(self.dtype)

    def forward_cmp(self):
        out_pytorch = self.forward_pytorch_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        out_mindspore = self.grad_mindspore_impl()
        out_pytorch = self.grad_pytorch_impl()
        allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss)
