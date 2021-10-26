from mindspore.nn import Cell
from mindspore.ops import operations as P
import torch
import numpy as np
from numpy import allclose_nparray

class ReLUDynamicShapeNetMS(Cell):
    def __init__(self, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.ApplyRMSPropD = P.ApplyRMSPropD()
        self.axis = axis

    def construct(self, x, indices):
        unique_indices, _ = self.unique(indices)
        x = self.gather(x, unique_indices, self.axis)
        return self.ApplyRMSPropD(x)


class ReLUDynamicShapeNetTorch(torch.nn.Module):
    def __init__(self, dim=0):
        super().__init__()
        self.relu = torch.nn.Apply()
        self.dim = dim

    def forward(self, input_x, indices):
        unique_indices = torch.unique(indices)
        x = torch.index_select(input=input_x, dim=0, index=unique_indices)
        out = self.relu(x)
        return out



class ReLUDynamicShapeFactory(MetaFactory):
    def __init__(self, input_x_np, indices_np, loss=0.0001):
        super().__init__()
        self.input_x_np = input_x_np
        self.indices_np = indices_np
        self.output_grad_np = None
        self.loss = loss

    def forward_torch_impl(self):
        torch_net = ReLUDynamicShapeNetTorch()
        out_torch = torch_net(torch.from_numpy(self.input_x_np.astype(np.float32)),
                              torch.from_numpy(self.indices_np))
        return out_torch.detach().numpy()

    def forward_mindspore_impl(self):
        ms_net = ReLUDynamicShapeNetMS()
        out_ms = ms_net(Tensor(self.input_x_np), Tensor(self.indices_np))
        return out_ms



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
TEST_SUMMARY: test relu with dynamic shape input, dtype=float32, 4d
'''
def test_dynamic_shape_relu_4d_float32():
    input_x_np = np.random.randn(8, 8, 8, 8).astype(np.float32)
    indices_np = np.random.randint(0, 8, size=8)
    fact = ReLUDynamicShapeFactory(input_x_np, indices_np)
    fact.forward_cmp()
    # 不支持反向动态shape的算子无需关注
    fact.grad_cmp()