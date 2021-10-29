import torch
import math
import numpy as np
from mindspore.ops.operations.nn_ops import Conv3DTranspose
from mindspore.nn import Cell
from mindspore import Tensor
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfAllInputsAndParams
from torch.nn import functional as torch_f


@wrap_op
class Conv3DTransposeNet(Cell):
    def __init__(self, in_channel, out_channel, kernel_size, mode=1, pad_mode='pad', pad=0,
                 stride=1, dilation=1, group=1, output_padding=0, data_format='NCDHW'):
        super().__init__()
        self.conv3dtranspose = Conv3DTranspose(in_channel, out_channel, kernel_size, mode, pad_mode,
                                               pad, stride, dilation, group, output_padding,
                                               data_format)

    def construct(self, dout, weight):
        out = self.conv3dtranspose(dout, weight)
        return out


def padding_torch(x_shape, stride, dilation, kernel_size):
    d_out = x_shape[2] * stride[0]
    h_out = x_shape[3] * stride[1]
    w_out = x_shape[4] * stride[2]

    pad_needed_d = max(0, (x_shape[2] - 1) * stride[0] + dilation[0] * (
            kernel_size[0] - 1) + 1 - d_out)
    pad_head = math.floor(pad_needed_d / 2)
    pad_tail = pad_needed_d - pad_head

    pad_needed_h = max(0, (x_shape[3] - 1) * stride[1] + dilation[1] * (
            kernel_size[1] - 1) + 1 - h_out)
    pad_top = math.floor(pad_needed_h / 2)
    pad_bottom = pad_needed_h - pad_top

    pad_needed_w = max(0, (x_shape[4] - 1) * stride[2] + dilation[2] * (
            kernel_size[2] - 1) + 1 - w_out)
    pad_left = math.floor(pad_needed_w / 2)
    pad_right = pad_needed_w - pad_left
    pad_list = (pad_head, pad_tail, pad_top, pad_bottom, pad_left, pad_right)
    return pad_list


class Conv3DTransposeFactory(OpsFactory):
    def __init__(self, dout_shape, in_channel, out_channel, kernel_size, mode=1, pad_mode='pad',
                 pad=0, stride=1, dilation=1, group=1, output_padding=0, data_format="NCDHW",
                 dtype=np.float16, weight_dtype=np.float16, has_bias=False):
        super().__init__(dtype=dtype)
        self.dtype = dtype
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.mode = mode
        self.kernel_size = kernel_size
        self.pad = pad
        self.pad1 = pad
        self.stride = stride
        self.dilation = dilation
        self.group = group
        self.output_padding = output_padding
        self.data_format = data_format
        self.output_grad_np = None
        self.has_bias = has_bias

        self.dout = np.random.randn(*dout_shape).astype(np.float16).astype(dtype=dtype)
        self.weight = np.random.randn(in_channel, out_channel // group, *kernel_size).astype(
            np.float16).astype(weight_dtype)

        self.dilation_torch = self.dilation
        if isinstance(self.dilation, int):
            self.dilation_torch = (1, self.dilation, self.dilation)
            self.dilation_torch1 = [self.dilation, self.dilation, self.dilation]

        self.stride_torch = self.stride
        if isinstance(self.stride, int):
            self.stride_torch = (self.stride, self.stride, self.stride)

        self.pad_mode = pad_mode
        if self.pad_mode == 'same':
            self.pad = 0
            self.output_padding = 0
            self.pad_list = padding_torch(dout_shape, self.stride_torch, self.dilation_torch,
                                          self.kernel_size)
            padding_torch_h = min(self.pad_list[0], self.pad_list[1])
            padding_torch_w = min(self.pad_list[2], self.pad_list[3])
            padding_torch_d = min(self.pad_list[4], self.pad_list[5])
            self.padding_torch = (padding_torch_h, padding_torch_w, padding_torch_d)
        elif self.pad_mode == 'pad':
            if isinstance(self.pad, int):
                self.padding_torch = [self.pad, self.pad, self.pad]
            else:
                self.padding_torch = pad

            if isinstance(self.pad, tuple) and len(self.pad) == 3:
                self.pad = (
                    self.pad[0], self.pad[0], self.pad[1], self.pad[1], self.pad[2], self.pad[2])
                self.padding_torch = self.pad1
            elif isinstance(self.pad, tuple) and len(self.pad) == 6:
                padding_torch_h = min(self.pad1[0], self.pad1[1])
                padding_torch_w = min(self.pad1[2], self.pad1[3])
                padding_torch_d = min(self.pad1[4], self.pad1[5])
                self.padding_torch = (padding_torch_h, padding_torch_w, padding_torch_d)
            else:
                self.pad = pad
                self.padding_torch = pad
            self.output_padding = output_padding
        elif self.pad_mode == 'valid':
            self.pad = 0
            self.output_padding = 0
            self.padding_torch = 0
        else:
            self.pad = pad
            self.output_padding = output_padding
            self.padding_torch = pad

        self.output_padding_torch = self.output_padding
        if isinstance(self.output_padding, int):
            self.output_padding_torch = (
                self.output_padding, self.output_padding, self.output_padding)

    @staticmethod
    def slice_pytorch(pad_t, out):
        if pad_t < 0:
            pad = range(out - abs(pad_t))
        elif pad_t == 0:
            pad = range(out)
        else:
            pad = range(abs(pad_t), out)
        return pad

    def forward_mindspore_impl(self):
        dout = Tensor(self.dout)
        weight = Tensor(self.weight)
        net = Conv3DTransposeNet(self.in_channel, self.out_channel, self.kernel_size, self.mode,
                                 self.pad_mode, self.pad, self.stride,
                                 self.dilation, self.group, self.output_padding, self.data_format)
        net.set_train()
        out = net(dout, weight)
        return out.asnumpy()

    def forward_pytorch_impl(self):
        inputa = torch.from_numpy(self.dout.astype(np.float32))
        weight = torch.from_numpy(self.weight.astype(np.float32))
        if self.pad_mode == 'same' or (isinstance(self.pad, tuple) and len(self.pad1) == 6):
            net = torch.nn.ConvTranspose3d(in_channels=self.in_channel,
                                           out_channels=self.out_channel,
                                           kernel_size=self.kernel_size, stride=self.stride,
                                           padding=self.padding_torch,
                                           output_padding=self.output_padding,
                                           dilation=self.dilation_torch, groups=self.group,
                                           bias=False)
            net.register_parameter('weight', torch.nn.Parameter(weight))
            pytorch_out = net(inputa)
            if self.pad_mode == 'same':
                h = self.slice_pytorch((self.pad_list[0] - self.pad_list[1]), pytorch_out.shape[2])
                w = self.slice_pytorch((self.pad_list[2] - self.pad_list[3]), pytorch_out.shape[3])
                d = self.slice_pytorch((self.pad_list[4] - self.pad_list[5]), pytorch_out.shape[4])
                pytorch_out = pytorch_out.detach().numpy()[:, :, h, :, :]
                pytorch_out = pytorch_out[:, :, :, w, :]
                pytorch_out = pytorch_out[:, :, :, :, d]
            else:
                h = self.slice_pytorch((self.pad[0] - self.pad[1]), pytorch_out.shape[2])
                w = self.slice_pytorch((self.pad[2] - self.pad[3]), pytorch_out.shape[3])
                d = self.slice_pytorch((self.pad[4] - self.pad[5]), pytorch_out.shape[4])
                pytorch_out = pytorch_out.detach().numpy()[:, :, h, :, :]
                pytorch_out = pytorch_out[:, :, :, w, :]
                pytorch_out = pytorch_out[:, :, :, :, d]

        else:
            net = torch.nn.ConvTranspose3d(in_channels=self.in_channel,
                                           out_channels=self.out_channel,
                                           kernel_size=self.kernel_size, stride=self.stride,
                                           padding=self.padding_torch,
                                           output_padding=self.output_padding,
                                           dilation=self.dilation_torch, groups=self.group,
                                           bias=False)
            net.register_parameter('weight', torch.nn.Parameter(weight))
            pytorch_out = net(inputa)
            pytorch_out = pytorch_out.detach().numpy()[:, :, :, :, :]
        return pytorch_out.astype(self.dtype)

    def grad_mindspore_impl(self):
        dout = Tensor(self.dout)
        weight = Tensor(self.weight)
        output_grad = Tensor(self.output_grad_np)
        net = Conv3DTransposeNet(self.in_channel, self.out_channel, self.kernel_size, self.mode,
                                 self.pad_mode, self.pad, self.stride, self.dilation, self.group,
                                 self.output_padding, self.data_format)
        grad_net = GradOfAllInputsAndParams(net)
        grad_net.set_train()
        out_grad = grad_net(dout, weight, output_grad)
        return out_grad[0][0].asnumpy().astype(self.dtype), out_grad[0][1].asnumpy().astype(
            self.dtype)

    def grad_pytorch_impl(self):
        inputa = torch.from_numpy(self.dout.astype(np.float32))
        weight = torch.nn.Parameter(torch.from_numpy(self.weight.astype(np.float32)))
        if self.pad_mode == 'same' or (isinstance(self.pad, tuple) and len(self.pad1) == 6):
            net = torch.nn.ConvTranspose3d(in_channels=self.in_channel,
                                           out_channels=self.out_channel,
                                           kernel_size=self.kernel_size, stride=self.stride,
                                           padding=self.padding_torch,
                                           output_padding=self.output_padding,
                                           dilation=self.dilation_torch, groups=self.group,
                                           bias=False)
            net.register_parameter('weight', weight)
            inputa.requires_grad = True
            output = net(inputa)
            self.output_grad_np = np.random.randn(
                *list(self.forward_mindspore_impl().shape)).astype(np.float16).astype(
                self.dtype)
            output_grad = torch.from_numpy(self.output_grad_np.astype(np.float32))
            if self.pad_mode == 'same':
                pad_h = self.pad_list[0] - self.pad_list[1]
                pad_w = self.pad_list[2] - self.pad_list[3]
                pad_d = self.pad_list[4] - self.pad_list[5]
                if pad_h >= 0:
                    h = (abs(pad_h), 0)
                else:
                    h = (0, abs(pad_h))
                if pad_w >= 0:
                    w = (abs(pad_w), 0)
                else:
                    w = (0, abs(pad_w))
                if pad_d >= 0:
                    d = (abs(pad_d), 0)
                else:
                    d = (0, abs(pad_d))
                padding_t = d + w + h
            else:
                pad_h = self.pad[0] - self.pad[1]
                pad_w = self.pad[2] - self.pad[3]
                pad_d = self.pad[4] - self.pad[5]
                if pad_h >= 0:
                    h = (abs(pad_h), 0)
                else:
                    h = (0, abs(pad_h))
                if pad_w >= 0:
                    w = (abs(pad_w), 0)
                else:
                    w = (0, abs(pad_w))
                if pad_d >= 0:
                    d = (abs(pad_d), 0)
                else:
                    d = (0, abs(pad_d))
                padding_t = d + w + h
            output_grad = torch_f.pad(output_grad, padding_t)
            output.backward(gradient=output_grad)
        else:
            net = torch.nn.ConvTranspose3d(in_channels=self.in_channel,
                                           out_channels=self.out_channel,
                                           kernel_size=self.kernel_size, stride=self.stride,
                                           padding=self.padding_torch,
                                           output_padding=self.output_padding,
                                           dilation=self.dilation_torch, groups=self.group,
                                           bias=False)
            net.register_parameter('weight', weight)

            inputa.requires_grad = True
            output = net(inputa)
            self.output_grad_np = np.random.randn(*list(output.size())).astype(np.float16).astype(
                self.dtype)
            output_grad = torch.from_numpy(self.output_grad_np.astype(np.float32))
            output.backward(gradient=output_grad)
        return inputa.grad.numpy().astype(self.dtype), weight.grad.numpy().astype(self.dtype)

    def forward_cmp(self):
        out_pytorch = self.forward_pytorch_impl()
        out_mindspore = self.forward_mindspore_impl()
        if self.dtype == np.float16:
            allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss)
        else:
            allclose_nparray(out_pytorch, out_mindspore, self.loss * 10, self.loss * 10)

    def grad_cmp(self):
        input_grad_pytorch = self.grad_pytorch_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        if self.dtype == np.float16:
            allclose_nparray(input_grad_pytorch[0], input_grad_mindspore[0], self.loss, self.loss)
            allclose_nparray(input_grad_pytorch[1], input_grad_mindspore[1], self.loss, self.loss)
        else:
            allclose_nparray(input_grad_pytorch[0], input_grad_mindspore[0], self.loss * 10,
                             self.loss * 10)
            allclose_nparray(input_grad_pytorch[1], input_grad_mindspore[1], self.loss * 10,
                             self.loss * 10)
