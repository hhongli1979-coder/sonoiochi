import torch
import numpy as np
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops as ops
from ...meta import OpsFactory
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...grad import GradOfAllInputs


@wrap_op
class NLLLoss(Cell):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.nllloss = ops.NLLLoss(reduction)

    def construct(self, inputa, target, weight):
        return self.nllloss(inputa, target, weight)


class NLLLossFactory(OpsFactory):
    def __init__(self, input_shape, target_shape, weight_shape, reduction="mean", dtype=np.float32,
                 dtype2=np.int32, dtype3=np.float32):
        super().__init__(dtype=dtype)
        self.dtype = dtype
        self.dtype2 = dtype2
        self.dtype3 = dtype3
        self.reduction = reduction
        self.input_shape = input_shape
        self.input = np.random.random(input_shape).astype(self.dtype)
        self.target = np.random.random(target_shape).astype(self.dtype2)
        self.weight = np.random.random(weight_shape).astype(self.dtype3)
        self.out_grad_np = None

    def forward_mindspore_impl(self):
        input_ms = Tensor(self.input)
        target = Tensor(self.target)
        weight = Tensor(self.weight)
        net = NLLLoss(self.reduction)
        out = net(input_ms, target, weight)
        return out

    def forward_pytorch_impl(self):
        input_t = torch.from_numpy(self.input.astype(np.float32))
        target_t = torch.from_numpy(self.target.astype(np.int64))
        weight_t = torch.from_numpy(self.weight.astype(np.float32))
        net = torch.nn.NLLLoss(weight=weight_t, reduction=self.reduction)
        out = net(input_t, target_t)
        return out.numpy().astype(self.dtype)

    def grad_mindspore_impl(self):
        input_ms = Tensor(self.input)
        target = Tensor(self.target)
        weight = Tensor(self.weight)
        net = NLLLoss(reduction=self.reduction)
        grad_net = GradOfAllInputs(net, sens_param=False)
        grad_net.set_train()
        input_grad = grad_net(input_ms, target, weight)
        return input_grad

    def grad_pytorch_impl(self):
        input_t = torch.from_numpy(self.input.astype(np.float32))
        target_t = torch.from_numpy(self.target.astype(np.int64))
        weight_t = torch.from_numpy(self.weight.astype(np.float32))
        input_t.requires_grad = True
        net = torch.nn.NLLLoss(weight=weight_t, reduction=self.reduction)
        out = net(input_t, target_t)
        if self.reduction.lower() == "none":
            self.out_grad_np = np.ones(self.input_shape[0]).astype(np.float32)
            output_grad = torch.from_numpy(self.out_grad_np)
            out.backward(gradient=output_grad)
        else:
            out.backward()
        return input_t.grad.numpy().astype(self.dtype)

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_pytorch = self.forward_pytorch_impl()
        allclose_nparray(out_pytorch, out_mindspore[0].asnumpy(), self.loss, self.loss)

    def grad_cmp(self):
        out_pytorch = self.grad_pytorch_impl()
        out_mindspore = self.grad_mindspore_impl()
        allclose_nparray(out_pytorch, out_mindspore[0].asnumpy(), self.loss, self.loss)
        assert out_mindspore[1].shape == self.target.shape
        assert out_mindspore[2].shape == self.weight.shape
