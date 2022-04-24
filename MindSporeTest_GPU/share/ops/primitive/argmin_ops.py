import torch
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore as ms
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...meta import OpsFactory
import numpy as np
from mindspore.common.dtype import pytype_to_dtype


class Argmin(Cell):
    def __init__(self, axis, output_type=ms.int64):
        super().__init__()
        self.argmin = op.Argmin(axis=axis, output_type=output_type)

    def construct(self, inputs):
        return self.argmin(inputs)


class ArgminFactory(OpsFactory):
    def __init__(self, input_shape, axis, output_type_np=np.int64, dtype=np.float32):
        super().__init__(dtype=dtype)
        pro = 1
        for i in input_shape:
            pro *= i
        self.input_np = np.arange(pro).reshape(input_shape).astype(dtype)
        self.inputs = Tensor(self.input_np)
        self.axis = axis
        self.output_type = pytype_to_dtype(output_type_np)
        self.output_type_np = output_type_np

    def forward_mindspore_impl(self):
        net = Argmin(self.axis, self.output_type)
        out = net(self.inputs)
        return out.asnumpy()

    def forward_pytorch_impl(self):
        inputs = torch.from_numpy(self.input_np.copy().astype(np.float32))
        out = torch.argmin(inputs, self.axis)
        return out.numpy().astype(self.output_type_np)

    def forward_cmp(self):
        out_pytorch = self.forward_pytorch_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss)
