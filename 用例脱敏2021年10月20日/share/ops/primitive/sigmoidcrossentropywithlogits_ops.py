import numpy as np
import torch
from torch.nn import BCEWithLogitsLoss
from mindspore.common import dtype_to_nptype
from mindspore.common.tensor import Tensor
import mindspore.ops.operations as op
from mindspore.nn import Cell
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput


@wrap_op
class SigmoidCrossEntropyWithLogits(Cell):
    def __init__(self):
        super().__init__()
        self.sigmoidCrossEntropyWithLogits = op.SigmoidCrossEntropyWithLogits()

    def construct(self, logits, labels):
        return self.sigmoidCrossEntropyWithLogits(logits, labels)


class SigmoidCrossEntropyWithLogitsFactory(OpsFactory):
    def __init__(self, input_shape, dtype=np.float16):
        super().__init__(dtype=dtype)
        self.logits = np.random.uniform(0, 1, input_shape).astype(dtype)
        self.labels = np.random.randint(0, 2, input_shape).astype(dtype)
        self.output_grad_np = np.random.uniform(0, 1, input_shape).astype(dtype)

    def forward_mindspore_impl(self):
        logits = Tensor(self.logits)
        labels = Tensor(self.labels)
        net = SigmoidCrossEntropyWithLogits()
        out = net(logits, labels)
        return out.asnumpy()

    def forward_pytorch_impl(self):
        logits = torch.from_numpy(self.logits.astype(np.float32))
        labels = torch.from_numpy(self.labels.astype(np.float32))
        loss = BCEWithLogitsLoss(reduction='none')
        out = loss(logits, labels)
        if self.dtype != np.float32:
            return out.numpy().astype(self.dtype)
        else:
            return out.numpy()

    def grad_mindspore_impl(self):
        logits = Tensor(self.logits)
        labels = Tensor(self.labels)
        output_grad = Tensor(self.output_grad_np)
        net = SigmoidCrossEntropyWithLogits()
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(logits, labels, output_grad)
        return input_grad.asnumpy()

    def grad_pytorch_impl(self):
        logits = torch.from_numpy(self.logits.copy().astype(np.float32))
        labels = torch.from_numpy(self.labels.copy().astype(np.float32))
        logits.requires_grad = True
        loss = torch.nn.BCEWithLogitsLoss(reduction='none')
        out = loss(logits, labels)
        output_grad = torch.from_numpy(self.output_grad_np.copy().astype(np.float32))
        out.backward(gradient=output_grad)
        if self.dtype != np.float32:
            return logits.grad.numpy().astype(self.dtype)
        else:
            return logits.grad.numpy()

    def forward_cmp(self):
        out_pytorch = self.forward_pytorch_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_pytorch = self.grad_pytorch_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_pytorch, input_grad_mindspore, self.loss, self.loss)


class SigmoidCrossEntropyWithLogitsMock(SigmoidCrossEntropyWithLogitsFactory):
    def __init__(self, inputs=None, grads=None):
        input_logits = inputs[0]
        input_label = inputs[1]
        input_shape = input_logits.shape
        self.ms_type = input_logits.dtype

        super().__init__(input_shape=input_shape, dtype=dtype_to_nptype(self.ms_type))
        self.logits = input_logits.asnumpy()
        self.labels = input_label.asnumpy()

        if grads is None or len(grads) == 0:
            self.output_grad_np = None
        else:
            self.output_grad_np = grads[0].asnumpy()
