import torch
import mindspore.ops.operations as op
from mindspore.nn import Cell
from mindspore.common.tensor import Tensor
import numpy as np
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfAllInputs


@wrap_op
class Select(Cell):
    def __init__(self):
        super().__init__()
        self.select = op.Select()

    def construct(self, cond, inputa, inputb):
        return self.select(cond, inputa, inputb)


class SelectFactory(OpsFactory):
    def __init__(self, input_cond, inputa, inputb, dtype=np.float32, cond_idx=5):
        super().__init__(dtype=dtype)
        self.dtype = dtype
        input_cond = input_cond
        self.cond = input_cond > cond_idx
        self.input_a = inputa
        self.input_b = inputb
        self.output_np_grad = None

    def forward_pytorch_impl(self):
        cond = torch.from_numpy(self.cond)
        input_a = torch.from_numpy(self.input_a.astype(np.float32))
        input_b = torch.from_numpy(self.input_b.astype(np.float32))
        out_torch = torch.where(cond, input_a, input_b)
        return out_torch.numpy().astype(self.dtype)

    def forward_mindspore_impl(self):
        cond = Tensor(self.cond)
        input_a = Tensor(self.input_a)
        input_b = Tensor(self.input_b)
        net = Select()
        out_me = net(cond, input_a, input_b)
        return out_me.asnumpy()

    def grad_pytorch_impl(self):
        cond = torch.from_numpy(self.cond)
        input_a = torch.from_numpy(self.input_a.astype(np.float32))
        input_b = torch.from_numpy(self.input_b.astype(np.float32))
        input_a.requires_grad = True
        input_b.requires_grad = True
        out = torch.where(cond, input_a, input_b)
        if self.output_np_grad is None:
            self.output_np_grad = np.random.randn(*list(out.size())).astype(self.dtype)
        out.backward(gradient=torch.from_numpy(self.output_np_grad.astype(np.float32)))
        return input_a.grad.detach().numpy().astype(
            self.dtype), input_b.grad.detach().numpy().astype(self.dtype)

    def grad_mindspore_impl(self):
        cond = Tensor(self.cond)
        input_a = Tensor(self.input_a.astype(self.dtype))
        input_b = Tensor(self.input_b.astype(self.dtype))
        net = GradOfAllInputs(Select())
        net.set_train()
        out_grad = Tensor(self.output_np_grad)
        out = net(cond, input_a, input_b, out_grad)
        return out[1].asnumpy(), out[2].asnumpy()

    def forward_cmp(self):
        out_torch = self.forward_pytorch_impl()
        out_me = self.forward_mindspore_impl()
        allclose_nparray(out_torch, out_me, self.loss, self.loss)

    def grad_cmp(self):
        torch_0, torch_1 = self.grad_pytorch_impl()
        ms_0, ms_1 = self.grad_mindspore_impl()
        allclose_nparray(torch_0, ms_0, self.loss, self.loss)
        allclose_nparray(torch_1, ms_1, self.loss, self.loss)


class SelectMock(SelectFactory):
    def __init__(self, inputs=None, grads=None):
        input_cond = inputs[0].asnumpy()
        input_x = inputs[1].asnumpy()
        input_y = inputs[2].asnumpy()
        cond_idx = inputs[3] if len(inputs) > 3 else 5
        self.dtype = input_x.dtype

        super().__init__(input_cond=input_cond, inputa=input_x, inputb=input_y, dtype=self.dtype,
                         cond_idx=cond_idx)

        if grads is None or len(grads) == 0:
            self.output_np_grad = None
        else:
            self.output_np_grad = grads[0].asnumpy()
