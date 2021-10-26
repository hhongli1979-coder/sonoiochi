import torch
import numpy as np
from mindspore import Tensor
from mindspore.common import dtype_to_nptype
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
from ...utils import get_padding_of_same_mode_3d
from torch.nn import functional as torch_f


@wrap_op
class AvgPool3D(Cell):
    def __init__(self, pad, kernel_size=1, strides=1, pad_mode="valid", ceil_mode=False,
                 count_include_pad=True, divisor_override=0, data_format='NCDHW'):
        super().__init__()
        self.avgpool3d = op.AvgPool3D(kernel_size=kernel_size, strides=strides, pad_mode=pad_mode,
                                      pad=pad, ceil_mode=ceil_mode,
                                      count_include_pad=count_include_pad,
                                      divisor_override=divisor_override, data_format=data_format)

    def construct(self, input_x):
        return self.avgpool3d(input_x)


class AvgPool3DMock(OpsFactory):
    def __init__(self, attributes={'kernel_size': 1, "strides": 1, "pad_mode": "valid",
                                   "ceil_mode": False, "count_include_pad": True,
                                   "divisor_override": 0, "data_format": "NCDHW"}, inputs=None,
                 grads=None):
        self.ms_type = inputs[0].dtype
        super().__init__(dtype=dtype_to_nptype(self.ms_type))

        self.kernel_size = attributes.get('kernel_size', 1)
        self.strides = attributes.get('strides', 1)
        self.pad_mode = attributes.get('pad_mode', 'valid')
        self.pad = attributes['pad']
        self.ceil_mode = attributes.get('ceil_mode', False)
        self.count_include_pad = attributes.get('count_include_pad', True)
        self.divisor_override = attributes.get('divisor_override', 0)
        self.data_format = attributes.get('data_format', 'NCDHW')

        if self.divisor_override == 0:
            self.divisor_override_pt = None
        else:
            self.divisor_override_pt = self.divisor_override

        self.input_x = inputs[0]
        self.input_x_np = inputs[0].asnumpy()

        if grads is None or len(grads) == 0:
            self.output_grad_np = None
        else:
            self.output_grad_np = grads[0].asnumpy()

    def prepare_input_attrs_data_for_torch(self):
        if isinstance(self.kernel_size, int):
            self.kernel_shape = (self.kernel_size, self.kernel_size, self.kernel_size)
        else:
            self.kernel_shape = self.kernel_size

        if isinstance(self.strides, int):
            self.stride_shape = (self.strides, self.strides, self.strides)
        else:
            self.stride_shape = self.strides

        if isinstance(self.pad, tuple):
            if self.pad == (0, 0, 0, 0, 0, 0):
                self.padding_pt = (0, 0, 0)
            else:
                self.padding_pt = self.pad[4:] + self.pad[2:4] + self.pad[:2]
        else:
            self.padding_pt = self.pad

        _, _, d, h, w = self.input_x.shape
        self.input_shape = (d, h, w)

    def forward_mindspore_impl(self):
        net = AvgPool3D(kernel_size=self.kernel_size, strides=self.strides, pad_mode=self.pad_mode,
                        pad=self.pad, ceil_mode=self.ceil_mode,
                        count_include_pad=self.count_include_pad,
                        divisor_override=self.divisor_override, data_format=self.data_format)
        out = net(self.input_x)
        return out.asnumpy()

    def grad_mindspore_impl(self):
        if self.output_grad_np is None:
            self.output_grad_np = self.forward_mindspore_impl().astype(np.float16).astype(
                self.dtype)

        net = AvgPool3D(kernel_size=self.kernel_size, strides=self.strides, pad_mode=self.pad_mode,
                        pad=self.pad, ceil_mode=self.ceil_mode,
                        count_include_pad=self.count_include_pad,
                        divisor_override=self.divisor_override, data_format=self.data_format)

        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(self.input_x, Tensor(self.output_grad_np))
        return input_grad.asnumpy()

    def forward_pytorch_impl(self):
        self.prepare_input_attrs_data_for_torch()
        input_py = torch.from_numpy(self.input_x_np.copy().astype(np.float32))
        if isinstance(self.pad, tuple) and self.pad != (0, 0, 0, 0, 0, 0):
            input_py = torch_f.pad(input_py, self.padding_pt)

            net = torch.nn.AvgPool3d(kernel_size=self.kernel_size, stride=self.strides,
                                     padding=0,
                                     ceil_mode=self.ceil_mode,
                                     count_include_pad=self.count_include_pad,
                                     divisor_override=self.divisor_override_pt)
        else:
            net = torch.nn.AvgPool3d(kernel_size=self.kernel_size, stride=self.strides,
                                     padding=self.padding_pt,
                                     ceil_mode=self.ceil_mode,
                                     count_include_pad=self.count_include_pad,
                                     divisor_override=self.divisor_override_pt)

        if self.pad_mode == 'same':
            padding = torch.nn.ConstantPad3d(
                get_padding_of_same_mode_3d(self.input_shape, self.kernel_shape, self.stride_shape),
                0)
            padding_py = padding(input_py)
            out = net(padding_py)
        else:
            out = net(input_py)

        if self.dtype != np.float32:
            return out.detach().numpy().astype(self.dtype)
        else:
            return out.detach().numpy()

    def grad_pytorch_impl(self):
        self.prepare_input_attrs_data_for_torch()
        input_py = torch.from_numpy(self.input_x_np.copy().astype(np.float32))

        out_grad = torch.from_numpy(self.output_grad_np.copy().astype(np.float32))
        if isinstance(self.pad, tuple) and self.pad != (0, 0, 0, 0, 0, 0):
            input_py.requires_grad = True
            input_a = torch_f.pad(input_py, self.padding_pt)

            net = torch.nn.AvgPool3d(kernel_size=self.kernel_size, stride=self.strides,
                                     padding=0,
                                     ceil_mode=self.ceil_mode,
                                     count_include_pad=self.count_include_pad,
                                     divisor_override=self.divisor_override_pt)

            if self.pad_mode == 'same':
                get_padding = get_padding_of_same_mode_3d(self.input_shape, self.kernel_shape,
                                                          self.stride_shape)
                if get_padding != (0, 0, 0, 0, 0, 0,):
                    padding = torch.nn.ConstantPad3d(get_padding, 0)
                    padding_py = padding(input_a)
                    out = net(padding_py)
                else:
                    out = net(input_a)
            else:
                out = net(input_a)

        else:
            input_py.requires_grad = True
            net = torch.nn.AvgPool3d(kernel_size=self.kernel_size, stride=self.strides,
                                     padding=self.padding_pt,
                                     ceil_mode=self.ceil_mode,
                                     count_include_pad=self.count_include_pad,
                                     divisor_override=self.divisor_override_pt)

            if self.pad_mode == 'same':
                get_padding = get_padding_of_same_mode_3d(self.input_shape, self.kernel_shape,
                                                          self.stride_shape)
                if get_padding != (0, 0, 0, 0, 0, 0,):
                    padding = torch.nn.ConstantPad3d(get_padding, 0)
                    padding_py = padding(input_py)
                    out = net(padding_py)
                else:
                    out = net(input_py)
            else:
                out = net(input_py)

        out.backward(gradient=out_grad)
        if self.dtype != np.float32:
            return input_py.grad.numpy().astype(self.dtype)
        else:
            return input_py.grad.numpy()

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_torch = self.forward_pytorch_impl()
        try:
            allclose_nparray(out_torch, out_mindspore, self.loss, self.loss)
        except AssertionError:
            allclose_nparray(out_torch, out_mindspore, self.loss * 10, self.loss * 10)

    def grad_cmp(self):
        out_mindspore = self.grad_mindspore_impl()
        out_torch = self.grad_pytorch_impl()
        try:
            allclose_nparray(out_torch, out_mindspore, self.loss, self.loss)
        except AssertionError:
            allclose_nparray(out_torch, out_mindspore, self.loss * 10, self.loss * 10)
