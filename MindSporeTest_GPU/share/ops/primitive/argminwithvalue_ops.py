import torch
from mindspore import Tensor
from mindspore.common import dtype_to_nptype
from mindspore.nn import Cell
import mindspore.ops.operations as op
import mindspore as ms
from ...utils import allclose_nparray
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
import numpy as np


class ArgMinWithValue(Cell):
    def __init__(self, axis, keep_dims):
        super().__init__()
        self.op = op.ArgMinWithValue(axis, keep_dims)

    def construct(self, inputs):
        return self.op(inputs)


class ArgMinWithValueFactory(OpsFactory):
    def __init__(self, input_shape, axis, keep_dims, dtype=np.float16):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype=dtype)
        self.output_grad_np = None
        self.axis = axis
        self.keep_dims = keep_dims

    def forward_mindspore_impl(self):
        input_ms = Tensor(self.input_np)
        net = ArgMinWithValue(self.axis, self.keep_dims)
        index, out = net(input_ms)
        return index.asnumpy().reshape(1, -1), out.asnumpy()

    def forward_numpy_impl(self):
        index = np.argmin(self.input_np, axis=self.axis)
        value = np.amin(self.input_np, axis=self.axis, keepdims=self.keep_dims)
        return index.reshape(1, -1), value

    def grad_mindspore_impl(self):
        input_ms = Tensor(self.input_np)
        output_grad = Tensor(self.output_grad_np, ms.int32)
        output_grad_2 = Tensor(self.output_grad_np)
        net = ArgMinWithValue(axis=self.axis, keep_dims=self.keep_dims)
        grad_net = GradOfFirstInput(net, real_inputs_count=1)
        grad_net.set_train()
        input_grad = grad_net(input_ms, output_grad, output_grad_2)
        return input_grad.asnumpy()

    def grad_pytorch_impl(self):
        input_pt = torch.from_numpy(self.input_np.copy().astype(np.float32))
        input_pt.requires_grad = True
        out = torch.min(input_pt, dim=self.axis, keepdim=self.keep_dims)
        if self.output_grad_np is None:
            self.output_grad_np = np.random.randn(*tuple(out[0].shape)).astype(self.dtype)
        output_grad = torch.from_numpy(self.output_grad_np.copy().astype(np.float32))
        out[0].backward(gradient=output_grad)
        return input_pt.grad.numpy().astype(self.dtype)

    def forward_cmp(self):
        out_numpy = self.forward_numpy_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_numpy[0], out_mindspore[0], self.loss, self.loss)
        allclose_nparray(out_numpy[1], out_mindspore[1], self.loss, self.loss)

    def grad_cmp(self):
        input_grad_pytorch = self.grad_pytorch_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_pytorch, input_grad_mindspore, self.loss, self.loss)


class ArgMinWithValueMock(ArgMinWithValueFactory):
    def __init__(self, attributes={'axis': 0, 'keep_dims': False}, inputs=None, grads=None):
        input_x = inputs[0]
        self.ms_type = input_x.dtype
        self.input_shape = input_x.shape
        self.axis = attributes.get('axis', 0)
        self.keep_dims = attributes.get('keep_dims', False)
        super().__init__(input_shape=self.input_shape, axis=self.axis, keep_dims=self.keep_dims,
                         dtype=dtype_to_nptype(self.ms_type))
        self.input_np = input_x.asnumpy()

        if grads is None or len(grads) == 0:
            self.output_grad_np = None
        else:
            self.output_grad_np = grads[0].asnumpy()
