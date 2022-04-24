import torch
import torch.nn as nn
import numpy as np
import mindspore.nn as mn
from mindspore.common import dtype_to_nptype
from ...utils import allclose_nparray
from ...meta import OpsFactory
import mindspore.ops.composite as C


class Cummin(mn.Cell):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def construct(self, x):
        return C.cummin(x, self.axis)


class CumminPytorch(nn.Module):
    def __init__(self, axis):
        super(CumminPytorch, self).__init__()
        self.axis = axis

    def forward(self, input_x):
        return torch.cummin(input_x, self.axis)


class CumminMock(OpsFactory):
    def __init__(self, attributes={'axis': 0}, inputs=None, grads=None):
        self.ms_type = inputs[0].dtype
        super().__init__(dtype=dtype_to_nptype(self.ms_type))
        self.axis = attributes.get('axis')
        self.input_x_np = inputs[0].asnumpy()
        self.input_x = inputs[0]

        if grads is None or len(grads) == 0:
            self.out_grad_np = None
        else:
            self.out_grad_np = grads[0].asnumpy()

    def forward_mindspore_impl(self):
        net = Cummin(axis=self.axis)
        out1, out2 = net(self.input_x)
        return [out1.asnumpy(), out2.asnumpy()]

    def forward_pytorch_impl(self):
        input_x = torch.from_numpy(self.input_x_np.astype(np.float32))
        net = CumminPytorch(axis=self.axis)
        output = net(input_x)
        return [output[0].detach().numpy().astype(self.dtype),
                output[1].detach().numpy().astype(self.dtype)]

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_pytorch = self.forward_pytorch_impl()
        for index in range(2):
            allclose_nparray(out_pytorch[index], out_mindspore[index], self.loss, self.loss)
