from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore import Tensor
import numpy as np
import torch
from ..share.meta import MetaFactory
from ..share.utils import allclose_nparray


class MinimumDynamicShapeNetMS(Cell):
    def __init__(self, indices, x_is_dynamic, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.minimum = P.Minimum()
        self.axis = axis
        self.indices = indices
        self.x_is_dynamic = x_is_dynamic

    def dynamic(self, inp):
        unique_indices, _ = self.unique(self.indices)
        return self.gather(inp, unique_indices, self.axis)
      
    def construct(self, x, y):
        if self.x_is_dynamic:
            x = self.dynamic(x)
            y = y[0]
        else:
            x = x[0]
            y = self.dynamic(y)

        return self.minimum(x, y)


class MinimumDynamicShapeNetTorch(torch.nn.Module):
    def __init__(self, indices, x_is_dynamic, dim=0):
        super().__init__()
        self.minimum = torch.minimum
        self.dim = dim
        self.indices = indices
        self.x_is_dynamic = x_is_dynamic

    def dynamic(self, inp):
        unique_indices = torch.unique(self.indices)
        return torch.index_select(input=inp, dim=0, index=unique_indices)

    def forward(self, x, y):
        if self.x_is_dynamic:
            x = self.dynamic(x)
            y = y[0]
        else:
            x = x[0]
            y = self.dynamic(y)

        out = self.minimum(x, y)
        return out


class MinimumDynamicShapeFactory(MetaFactory):
    def __init__(self, input_x_np, input_y_np, indices_np, x_is_dynamic, loss=0.0001):
        super().__init__()
        self.input_x_np = input_x_np
        self.input_y_np = input_y_np
        self.indices_np = np.sort(indices_np)
        self.x_is_dynamic = x_is_dynamic
        self.loss = loss


    def forward_torch_impl(self):
        input_x = torch.from_numpy(self.input_x_np.astype(np.float32))
        input_y = torch.from_numpy(self.input_y_np.astype(np.float32))
        indices = torch.from_numpy(self.indices_np)
        torch_net = MinimumDynamicShapeNetTorch(indices,
                                                self.x_is_dynamic)
        out_torch = torch_net(input_x, input_y)
        return out_torch.detach().numpy()

    def forward_mindspore_impl(self):
        ms_net = MinimumDynamicShapeNetMS(Tensor(self.indices_np), 
                                          self.x_is_dynamic)
        out_ms = ms_net(Tensor(self.input_x_np), 
                        Tensor(self.input_y_np))
        return out_ms


    def forward_cmp(self):
        out_tf = self.forward_torch_impl()
        out_ms = self.forward_mindspore_impl().asnumpy()
        allclose_nparray(out_tf, out_ms, self.loss, self.loss)

    def grad_cmp(self):
        pass


'''
TEST_SUMMARY: test minimum with dynamic shape input, dtype=float16, 2d
'''
def test_dynamic_shape_minimum_2d_float16():
    input_x_np = np.random.randn(4, 4).astype(np.float16)
    input_y_np = np.random.randn(4, 4).astype(np.float16)
    indices_np = np.random.randint(0, 4, size=4)
    x_is_dynamic = np.random.randint(0, 2)
    print(input_x_np)
    print(input_y_np)
    print(indices_np)
    fact = MinimumDynamicShapeFactory(input_x_np, input_y_np,
                                      indices_np, x_is_dynamic)
    '''
    import pdb
    pdb.set_trace()
    '''
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test minimum with dynamic shape input, dtype=float32, 4d
'''
def test_dynamic_shape_minimum_4d_float32():
    input_x_np = np.random.randn(8, 8, 8, 8).astype(np.float32)
    input_y_np = np.random.randn(8, 8, 8, 8).astype(np.float32)
    indices_np = np.random.randint(0, 8, size=8)
    x_is_dynamic = np.random.randint(0, 2)
    fact = MinimumDynamicShapeFactory(input_x_np, input_y_np,
                                      indices_np, x_is_dynamic)
    fact.forward_cmp()
    fact.grad_cmp()

'''
TEST_SUMMARY: test minimum with dynamic shape input, dtype=float32, 3d
'''
def test_dynamic_shape_minimum_3d_float32():
    input_x_np = np.random.randn(128, 128, 32).astype(np.float32)
    input_y_np = np.random.randn(128, 128, 32).astype(np.float32)
    indices_np = np.random.randint(0, 128, size=128)
    x_is_dynamic = np.random.randint(0, 2)
    fact = MinimumDynamicShapeFactory(input_x_np, input_y_np,
                                      indices_np, x_is_dynamic)
    fact.forward_cmp()
    fact.grad_cmp()

'''
TEST_SUMMARY: test minimum with dynamic shape input, dtype=(float32,float16) 3d
'''
def test_dynamic_shape_minimum_3d_float32_16():
    input_x_np = np.random.randn(128, 128, 32).astype(np.float32)
    input_y_np = np.random.randn(128, 128, 32).astype(np.float16)
    indices_np = np.random.randint(0, 128, size=128)
    x_is_dynamic = np.random.randint(0, 2)
    fact = MinimumDynamicShapeFactory(input_x_np, input_y_np,
                                      indices_np, x_is_dynamic)
    fact.forward_cmp()
    fact.grad_cmp()
