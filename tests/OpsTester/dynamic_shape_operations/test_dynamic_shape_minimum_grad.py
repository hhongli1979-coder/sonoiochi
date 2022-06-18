import mindspore
from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore import Tensor
import numpy as np
import torch
from ..share.meta import MetaFactory
from ..share.utils import allclose_nparray
from ..share.grad import GradOfFirstInput


class MinimumDynamicShapeNetMS(Cell):
    def __init__(self, indices, x_is_dynamic, axis=0):
        super().__init__()
        self.unique = P.Unique()
        self.gather = P.Gather()
        self.minimum_grad = P.MinimumGrad()
        self.axis = axis
        self.indices = indices
        self.x_is_dynamic = x_is_dynamic

    def dynamic(self, x, dout):
        unique_indices, _ = self.unique(self.indices)
        x = self.gather(x, unique_indices, self.axis)
        dout = self.gather(dout, unique_indices, self.axis)
        return x, dout

    def construct(self, x, y, dout):
        if self.x_is_dynamic:
            x, dout = self.dynamic(x, dout)
            y = y[0]
        else:
            x = x[0]
            y, dout = self.dynamic(y, dout)

        return self.minimum_grad(x, y, dout)


class MinimumDynamicShapeNetTorch(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.minimum = torch.minimum

    def forward(self, x, y):
        out = self.minimum(x, y)
        return out


class MinimumDynamicShapeFactory(MetaFactory):
    def __init__(self, input_x_np, input_y_np, dout_grad_np, indices_np, x_is_dynamic, loss=0.0001):
        super().__init__()
        self.input_x_np = input_x_np
        self.input_y_np = input_y_np
        self.dout_grad_np = dout_grad_np
        self.indices_np = np.sort(indices_np)
        self.x_is_dynamic = x_is_dynamic
        self.output_grad_np = None
        self.loss = loss

    def forward_torch_impl(self):
        input_x = torch.from_numpy(self.input_x_np.astype(np.float32))
        input_y = torch.from_numpy(self.input_y_np.astype(np.float32))
        dout_grad = torch.from_numpy(self.dout_grad_np.astype(np.float32))
        indices = torch.from_numpy(self.indices_np)

        unique_indices = torch.unique(indices)
        if self.x_is_dynamic:
            input_x = torch.index_select(input=input_x,
                                         dim=0,
                                         index=unique_indices)
            input_y = input_y[0]
        else:
            input_y = torch.index_select(input=input_y,
                                         dim=0,
                                         index=unique_indices)
            input_x = input_x[0]

        dout_grad = torch.index_select(input=dout_grad,
                                       dim=0,
                                       index=unique_indices)


        input_x.requires_grad = True
        input_y.requires_grad = True

        net = MinimumDynamicShapeNetTorch()
        out = net(input_x, input_y)
        out.backward(gradient=dout_grad)

        return input_x.grad.numpy(), input_y.grad.numpy()

    def forward_mindspore_impl(self):
        ms_net = MinimumDynamicShapeNetMS(Tensor(self.indices_np),
                                          self.x_is_dynamic)
        out_ms = ms_net(Tensor(self.input_x_np, dtype=mindspore.float32),
                        Tensor(self.input_y_np, dtype=mindspore.float32),
                        Tensor(self.dout_grad_np))
        return out_ms


    def forward_cmp(self):
        out_tf = self.forward_torch_impl()
        out_ms = self.forward_mindspore_impl()
        for tf_grad, ms_grad in zip(out_tf, out_ms):
            allclose_nparray(tf_grad, ms_grad.asnumpy(), self.loss, self.loss)

    def grad_cmp(self):
        pass


'''
TEST_SUMMARY: test minimum with dynamic shape input, dtype=float16, 2d
'''
def test_dynamic_shape_minimum_2d_float16():
    input_x_np = np.random.randn(4, 4).astype(np.float16)
    input_y_np = np.random.randn(4, 4).astype(np.float16)
    dout_grad_np = np.random.randn(4, 4).astype(np.float16)
    indices_np = np.random.randint(0, 4, size=4)
    x_is_dynamic = np.random.randint(0, 2)
    fact = MinimumDynamicShapeFactory(input_x_np, input_y_np, dout_grad_np,
                                      indices_np, x_is_dynamic)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test minimum with dynamic shape input, dtype=float32, 4d
'''
def test_dynamic_shape_minimum_4d_float32():
    input_x_np = np.random.randn(8, 8, 8, 8).astype(np.float32)
    input_y_np = np.random.randn(8, 8, 8, 8).astype(np.float32)
    dout_grad_np = np.random.randn(8, 8, 8, 8).astype(np.float32)
    indices_np = np.random.randint(0, 8, size=8)
    x_is_dynamic = np.random.randint(0, 2)
    fact = MinimumDynamicShapeFactory(input_x_np, input_y_np, dout_grad_np,
                                      indices_np, x_is_dynamic)
    fact.forward_cmp()
    fact.grad_cmp()

'''
TEST_SUMMARY: test minimum with dynamic shape input, dtype=float32, 3d
'''
def test_dynamic_shape_minimum_3d_float32():
    input_x_np = np.random.randn(128, 128, 32).astype(np.float32)
    input_y_np = np.random.randn(128, 128, 32).astype(np.float32)
    dout_grad_np = np.random.randn(128, 128, 32).astype(np.float32)
    indices_np = np.random.randint(0, 128, size=128)
    x_is_dynamic = np.random.randint(0, 2)
    fact = MinimumDynamicShapeFactory(input_x_np, input_y_np, dout_grad_np,
                                      indices_np, x_is_dynamic)
    fact.forward_cmp()
    fact.grad_cmp()

'''
TEST_SUMMARY: test minimum with dynamic shape input, dtype=(float32,float16) 3d
'''
def test_dynamic_shape_minimum_3d_float32_16():
    input_x_np = np.random.randn(128, 128, 32).astype(np.float32)
    input_y_np = np.random.randn(128, 128, 32).astype(np.float16)
    dout_grad_np = np.random.randn(128, 128, 32).astype(np.float16)
    indices_np = np.random.randint(0, 128, size=128)
    x_is_dynamic = np.random.randint(0, 2)
    fact = MinimumDynamicShapeFactory(input_x_np, input_y_np, dout_grad_np,
                                      indices_np, x_is_dynamic)
    fact.forward_cmp()
    fact.grad_cmp()
