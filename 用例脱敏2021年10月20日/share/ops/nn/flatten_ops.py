import torch
import numpy as np
from mindspore import Tensor
from mindspore import nn
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...utils import tensor_to_numpy
from ...meta import OpsFactory
from ...grad import GradOfFirstInput


@wrap_op
class Flatten(nn.Flatten):
    def __init__(self):
        super().__init__()


class FlattenFactory(OpsFactory):
    def __init__(self, input_shape, dtype=np.float16):
        super().__init__(dtype=dtype)
        self.input_shape = input_shape
        if dtype == np.uint16 or dtype == np.uint32 or dtype == np.uint64:
            self.input_np = np.random.randint(0, 10000, size=input_shape).astype(dtype)
        else:
            self.input_np = np.random.randn(*input_shape).astype(dtype)
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        input_tensor = Tensor(self.input_np)
        net = Flatten()
        out = net(input_tensor)
        return out.asnumpy()

    def forward_pytorch_impl(self):
        torch_input = torch.from_numpy(self.input_np.astype(np.float32))
        if len(self.input_shape) == 1:
            out = torch.flatten(torch_input).reshape(*self.input_shape, 1)
        else:
            out = torch.flatten(torch_input, start_dim=1)
        return out.numpy().astype(self.dtype)

    def grad_mindspore_impl(self):
        input_tensor = Tensor(self.input_np)
        output_grad = Tensor(self.output_grad_np)
        net = Flatten()
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(input_tensor, output_grad)
        return input_grad.asnumpy()

    def grad_pytorch_impl(self):
        torch_input = torch.from_numpy(self.input_np.astype(np.float32))
        torch_input.requires_grad = True
        if len(self.input_shape) == 1:
            out = torch.flatten(torch_input).reshape(*self.input_shape, 1)
        else:
            out = torch.flatten(torch_input, start_dim=1)
        if self.output_grad_np is None:
            if self.dtype == np.uint16 or self.dtype == np.uint32 or self.dtype == np.uint64:
                self.output_grad_np = np.random.randint(0, 10000, size=list(out.size())).astype(
                    self.dtype)
            else:
                self.output_grad_np = np.random.randn(*list(out.size())).astype(self.dtype)
        output_grad = torch.from_numpy(self.output_grad_np.astype(np.float32))
        out.backward(gradient=output_grad)
        return torch_input.grad.numpy().astype(self.dtype)

    def forward_cmp(self):
        out_pytorch = self.forward_pytorch_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_pytorch = self.grad_pytorch_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_pytorch, input_grad_mindspore, self.loss, self.loss)


class FlattenMock(FlattenFactory):
    def __init__(self, inputs=None, grads=None):
        input_np = tensor_to_numpy(inputs[0])
        input_shape = input_np.shape
        dtype = input_np.dtype
        FlattenFactory.__init__(self, input_shape, dtype=dtype)
        self.input_np = input_np
        if grads is not None:
            self.output_grad_np = grads[0]

