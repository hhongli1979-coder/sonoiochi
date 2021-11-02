import torch
import numpy as np
from mindspore.common.tensor import Tensor
import mindspore.ops.operations as op
from mindspore.nn import Cell
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput


@wrap_op
class BinaryCrossEntropy(Cell):
    def __init__(self, reduction='mean', weight=None):
        super().__init__()
        self.weight = weight
        self.binarycrossentropy = op.BinaryCrossEntropy(reduction)

    def construct(self, input_x, input_y):
        return self.binarycrossentropy(input_x, input_y, self.weight)


class BinaryCrossEntropyFactory(OpsFactory):
    def __init__(self, input_shape, reduction='mean', weight=None, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_x = np.random.random(input_shape).astype(dtype)
        self.input_y = np.random.randn(*input_shape).astype(dtype)
        if weight is None:
            self.weight = weight
        else:
            self.weight = np.random.randn(*weight).astype(dtype)
        self.reduction = reduction
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        input_x = Tensor(self.input_x)
        input_y = Tensor(self.input_y)
        if self.weight is not None:
            weight = Tensor(self.weight)
        else:
            weight = self.weight
        net = BinaryCrossEntropy(self.reduction, weight)
        out = net(input_x, input_y)
        return out.asnumpy()

    def forward_pytorch_impl(self):
        input = torch.from_numpy(self.input_x.astype(np.float32))
        target = torch.from_numpy(self.input_y.astype(np.float32))
        if self.weight is not None:
            weight = torch.from_numpy(self.weight.astype(np.float32))
        else:
            weight = self.weight
        loss = torch.nn.BCELoss(weight=weight, reduction=self.reduction)
        out = loss(input, target)
        if self.dtype != np.float32:
            return out.numpy().astype(self.dtype)
        else:
            return out.numpy()

    def grad_mindspore_impl(self):
        input_x = Tensor(self.input_x)
        input_y = Tensor(self.input_y)
        output_grad = Tensor(self.output_grad_np)
        if self.weight is not None:
            weight = Tensor(self.weight)
        else:
            weight = self.weight
        net = BinaryCrossEntropy(self.reduction, weight)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(input_x, input_y, output_grad)
        return input_grad.asnumpy()

    def grad_pytorch_impl(self):
        input_x = torch.from_numpy(self.input_x.astype(np.float32))
        target = torch.from_numpy(self.input_y.astype(np.float32))
        if self.weight is not None:
            weight = torch.from_numpy(self.weight.astype(np.float32))
        else:
            weight = self.weight
        input_x.requires_grad = True
        loss = torch.nn.BCELoss(weight=weight, reduction=self.reduction)
        out = loss(input_x, target)
        self.output_grad_np = self.forward_mindspore_impl()
        output_grad = torch.from_numpy(self.output_grad_np.astype(np.float32))
        out.backward(gradient=output_grad)
        if self.dtype != np.float32:
            return input_x.grad.numpy().astype(self.dtype)
        else:
            return input_x.grad.numpy()

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_pytorch = self.forward_pytorch_impl()
        allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_pytorch = self.grad_pytorch_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_pytorch, input_grad_mindspore, self.loss, self.loss)
