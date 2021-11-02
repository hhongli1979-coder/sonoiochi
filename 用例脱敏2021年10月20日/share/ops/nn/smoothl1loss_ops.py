import torch
import mindspore.nn as nn
from mindspore.common.tensor import Tensor
import numpy as np
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput


@wrap_op
class SmoothL1Loss(nn.SmoothL1Loss):
    def __init__(self, beta=1.0):
        super().__init__(beta=beta)


class SmoothL1LossFactory(OpsFactory):
    def __init__(self, predict_shape, target_shape, beta=1.0, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.predict_input_np = np.abs(np.random.randn(*predict_shape).astype(dtype))
        self.target_input_np = np.abs(np.random.randn(*target_shape).astype(dtype))
        self.output_grad_np = None
        self.beta = beta

    def forward_mindspore_impl(self):
        predict_input = Tensor(self.predict_input_np)
        target_input = Tensor(self.target_input_np)
        net = SmoothL1Loss(self.beta)
        out = net(predict_input, target_input)
        return out.asnumpy()

    def forward_pytorch_impl(self):
        predict_input = torch.from_numpy(self.predict_input_np.astype(np.float32))
        target_input = torch.from_numpy(self.target_input_np.astype(np.float32))
        net = torch.nn.SmoothL1Loss(reduction='none')
        return net(predict_input, target_input).detach().numpy().astype(self.dtype)

    def grad_mindspore_impl(self):
        predict = Tensor(self.predict_input_np)
        target = Tensor(self.target_input_np)
        net = SmoothL1Loss(self.beta)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        output_grad = Tensor(self.output_grad_np)
        input_grad = grad_net(predict, target, output_grad)
        return input_grad.asnumpy()

    def grad_pytorch_impl(self):
        self.output_grad_np = np.abs(
            np.random.randn(*self.forward_pytorch_impl().shape).astype(self.dtype))
        predict = torch.from_numpy(self.predict_input_np.copy().astype(np.float32))
        target = torch.from_numpy(self.target_input_np.copy().astype(np.float32))
        net = torch.nn.SmoothL1Loss(reduction='none')
        predict.requires_grad = True
        output = net(predict, target)
        output_grad = torch.tensor(self.output_grad_np.copy().astype(np.float32))
        output.backward(gradient=output_grad)
        return predict.grad.detach().numpy().astype(self.dtype)

    def forward_cmp(self):
        out_torch = self.forward_pytorch_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_torch, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        out_torch = self.grad_pytorch_impl()
        out_mindspore = self.grad_mindspore_impl()
        allclose_nparray(out_torch, out_mindspore, self.loss, self.loss)
