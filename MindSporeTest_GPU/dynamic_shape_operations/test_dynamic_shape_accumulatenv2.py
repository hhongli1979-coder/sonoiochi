import numpy as np
import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
from ..share.meta import OpsFactory
from ..share.utils import allclose_nparray
from mindspore.ops import operations as op
from mindspore.common import dtype_to_nptype
from mindspore.ops import functional as F
from mindspore import numpy as mnp
from ..share.grad import GradOfAllInputs, GradOfFirstInput
from mindspore.scipy import ops as op
from mindspore.common import dtype as mstype
import torch

class CholeksyDynamicShapeNetMS(Cell):
    def __init__(self, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.choleksy = op.Choleksy()
        self.axis = axis

    def construct(self, x, indices):
        unique_indices, _ = self.unique(indices)
        x = self.gather(x, unique_indices, self.axis)
        return self.choleksy(x)


class CholeksyDynamicShapeNetTorch(torch.nn.Module):
    def __init__(self, dim=0):
        super().__init__()
        self.choleksy = torch.choleksy()
        self.dim = dim

    def forward(self, input_x, indices):
        unique_indices = torch.unique(indices)
        x = torch.index_select(input=input_x, dim=0, index=unique_indices)
        out = self.choleksy(x)
        return out

class CholeskyDynamicShapeFactory(MetaFactory):
    def __init__(self, input_x_np, indices_np, loss=0.0001):
        super().__init__()
        self.input_x_np = input_x_np
        self.indices_np = indices_np
        self.output_grad_np = None
        self.loss = loss

    def forward_torch_impl(self):
        torch_net = CholeskyDynamicShapeNetTorch()
        out_torch = torch_net(torch.from_numpy(self.input_x_np.astype(np.float32)),
                              torch.from_numpy(self.indices_np))
        return out_torch.detach().numpy()

    def forward_mindspore_impl(self):
        ms_net = CholeksyDynamicShapeNetMS()
        out_ms = ms_net(Tensor(self.input_x_np), Tensor(self.indices_np))
        return out_ms

    def grad_torch_impl(self):
        input_x = torch.from_numpy(self.input_x_np.astype(np.float32))
        indices = torch.from_numpy(self.indices_np)
        input_x.requires_grad = True
        net = CholeskyDynamicShapeNetTorch()
        out = net(input_x, indices)
        if self.output_grad_np is None:
            # shape = tuple(out.shape)
            self.output_grad_np = out
        out_grad = torch.from_numpy(self.output_grad_np.copy())
        out.backward(gradient=out_grad)
        return input_x.grad.numpy()

    # 不支持反向动态shape的算子无需关注
    def grad_mindspore_impl(self):
        grad_net = GradOfFirstInput(CholeskyDynamicShapeNetMS())
        grad_net.set_train()
        input_grad = grad_net(Tensor(self.input_x_np),
                              Tensor(self.input_x_np),
                              Tensor(self.output_grad_np))
        return input_grad.asnumpy()

    def forward_cmp(self):
        out_tf = self.forward_torch_impl()
        out_ms = self.forward_mindspore_impl()
        allclose_nparray(out_tf, out_ms.asnumpy(), self.loss, self.loss)

    # 不支持反向动态shape的算子无需关注
    def grad_cmp(self):
        input_grad_torch = self.grad_torch_impl()
        input_grad_ms = self.grad_mindspore_impl()
        allclose_nparray(input_grad_torch, input_grad_ms, self.loss, self.loss)


'''
TEST_SUMMARY: test relu with dynamic shape input, dtype=float32, 2d
'''
def test_dynamic_shape_cholesky_2d_float32():
    x = np.random.rand(3, 3).astype(np.float32)
    x = np.dot(x, x.transpose())
    input_x_np = x + x.T
    indices_np = np.random.randint(0, 3, size=3)
    fact = CholeskyDynamicShapeFactory(input_x_np, indices_np)
    fact.forward_cmp()
    fact.grad_cmp()

'''
TEST_SUMMARY: test relu with dynamic shape input, dtype=float32, 2d
'''
def test_dynamic_shape_cholesky_3d_float32():
    x1 = np.random.rand(2, 2).astype(np.float32)
    x1 = np.dot(x1, x1.transpose())
    x2 = np.random.rand(2, 2).astype(np.float32)
    x2 = np.dot(x2, x2.transpose())
    x = np.array([x1, x2])
    indices_np = np.random.randint(0, 2, size=2)
    fact = CholeskyDynamicShapeFactory(x, indices_np)
    fact.forward_cmp()
    fact.grad_cmp()

'''
TEST_SUMMARY: test relu with dynamic shape input, dtype=float32, 2d
'''
def test_dynamic_shape_cholesky_4d_float32():
    x = []
    for i in range(4):
        tmp = np.random.rand(2, 2).astype(np.float32)
        tmp = np.dot(tmp, tmp.transpose())
        tmp = tmp + tmp.T
        x.append(tmp)
    x = np.concatenate(x)
    x = x.reshape(2, 2, 2, 2)
    indices_np = np.random.randint(0, 2, size=2)
    fact = CholeskyDynamicShapeFactory(x, indices_np)
    fact.forward_cmp()
    fact.grad_cmp()