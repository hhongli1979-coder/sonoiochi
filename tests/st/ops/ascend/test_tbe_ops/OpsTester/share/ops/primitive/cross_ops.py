import numpy as np
import torch
from mindspore.ops import operations as op
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
from mindspore.common import dtype_to_nptype
from mindspore.common import dtype as mstype
from ...meta import OpsFactory
from ...utils import allclose_nparray
from ...grad import GradOfAllInputs


class Cross(Cell):
    def __init__(self,dim=-65530):
        super(Cross, self).__init__()
        self.Cross = op.Cross(dim=dim)
    def construct(self, input1,input2):
        return self.Cross(input1,input2)


class CrossMock(OpsFactory):
    def __init__(self, attributes={'dim': -65530}, inputs=None, grads=None):
        self.input_type_ms = inputs[0].dtype
        self.input_type = dtype_to_nptype(self.input_type_ms)
        super().__init__(dtype=self.input_type)
        self.dim = attributes.get('dim', -65530)
        self.input_x1 = inputs[0]
        self.input_x2 = inputs[1]
        if grads is None or len(grads) == 0:
            self.out_grad_np = None
        else:
            self.out_grad_np = grads[0].asnumpy()

    def forward_mindspore_impl(self):
        net = Cross(dim=self.dim)
        out = net(self.input_x1, self.input_x2)
        return out.asnumpy()

    def forward_pytorch_impl(self):
        dim_torch = self.dim
        if self.input_type==np.float16:
            input_x1_torch = torch.from_numpy(self.input_x1.asnumpy().astype(np.float32))
            input_x2_torch = torch.from_numpy(self.input_x2.asnumpy().astype(np.float32))
            out_torch = torch.cross(input_x1_torch,input_x2_torch,dim_torch)
            return out_torch.numpy().astype(self.dtype)
        else:
            input_x1_torch = torch.from_numpy(self.input_x1.asnumpy())
            input_x2_torch = torch.from_numpy(self.input_x2.asnumpy())
            out_torch = torch.cross(input_x1_torch,input_x2_torch,dim_torch)
            return out_torch.numpy().astype(self.dtype)

    def grad_mindspore_impl(self):
        if self.out_grad_np is None:
            self.out_grad_np = self.forward_mindspore_impl()
        net = Cross(dim=self.dim)
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        input_grad = grad_net(self.input_x1, self.input_x2, Tensor(self.out_grad_np))
        return [g.asnumpy() for g in input_grad]

    def grad_pytorch_impl(self):
        if self.out_grad_np is None:
            self.out_grad_np = self.forward_mindspore_impl()
        dim_torch = self.dim
        if self.input_type==np.int32 or self.input_type==np.float16:
            input_x1_torch = torch.from_numpy(self.input_x1.asnumpy().astype(np.float32))
            input_x2_torch = torch.from_numpy(self.input_x2.asnumpy().astype(np.float32))
            grad_torch = torch.from_numpy(self.out_grad_np.astype(np.float32))
        else:
            input_x1_torch = torch.from_numpy(self.input_x1.asnumpy())
            input_x2_torch = torch.from_numpy(self.input_x2.asnumpy())
            grad_torch = torch.from_numpy(self.out_grad_np)
        input_x1_torch.requires_grad = True
        input_x2_torch.requires_grad = True
        out_torch = torch.cross(input_x1_torch, input_x2_torch, dim=dim_torch)
        out_torch.backward(grad_torch)
        dx1 = input_x1_torch.grad
        dx2 = input_x2_torch.grad
        return [dx1.numpy().astype(self.dtype), dx2.numpy().astype(self.dtype)]

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_torch = self.forward_pytorch_impl()
        allclose_nparray(out_torch, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_mindspore = self.grad_mindspore_impl()
        input_grad_torch = self.grad_pytorch_impl()
        for index in range(len(input_grad_torch)):
            allclose_nparray(input_grad_torch[index], input_grad_mindspore[index], self.loss, self.loss)
