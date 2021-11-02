import torch
import numpy as np
from mindspore.nn import Cell
from mindspore import Tensor
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfAllInputsAndParams
from mindspore.ops.operations.nn_ops import Conv3D
from torch.nn import functional as torch_f


@wrap_op
class Conv3dnet(Cell):
    def __init__(self, out_channel, kernel_size, mode=1, pad_mode='pad', pad=0, stride=1,
                 dilation=1, group=1, data_format='NCDHW'):
        super().__init__()
        self.conv3d = Conv3D(out_channel, kernel_size, mode,
                             pad_mode, pad, stride, dilation,
                             group, data_format)

    def construct(self, input_x, weight):
        return self.conv3d(input_x, weight)


class Conv3dFactory(OpsFactory):

    def __init__(self, input_shape, out_channel, kernal_size, mode=1,
                 pad_mode='pad', pad=0, stride=1, dilation=1,
                 group=1, dtype=np.float16, weight_dtype=np.float16,
                 data_format='NCDHW'):
        super().__init__(dtype=dtype)
        self.in_n, self.in_c, self.in_d, self.in_h, self.in_w = input_shape
        self.kernel_d, self.kernel_h, self.kernel_w = kernal_size
        self.out_channel = out_channel
        self.kernel_size = kernal_size
        self.mode = mode
        self.pad_mode = pad_mode
        self.pad1 = pad
        self.pad = pad

        self.stride = stride
        self.dilation = dilation
        self.group = group
        self.data_format = data_format
        self.output_grad_np = None

        self.input_np = np.random.randn(*input_shape).astype(np.float16).astype(dtype)
        weight_c_in = int(self.in_c / self.group)
        self.weight = np.random.randn(out_channel, weight_c_in, *kernal_size).astype(
            np.float16).astype(weight_dtype)

        self.dilation_torch = self.dilation
        if isinstance(self.dilation, int):
            self.dilation_torch = (self.dilation, self.dilation, self.dilation)

        if isinstance(self.pad, int):
            self.padding_torch = [self.pad, self.pad, self.pad]

        elif isinstance(self.pad, tuple) and len(self.pad) == 3:
            self.padding_torch = self.pad1
        else:
            self.padding_torch = self.pad1[4:] + self.pad1[2:4] + self.pad1[:2]

        if isinstance(self.pad, tuple) and len(self.pad) == 3:
            self.pad = (
                self.pad[0], self.pad[0], self.pad[1], self.pad[1], self.pad[2], self.pad[2])
        else:
            self.pad = pad

        tmp_stride = self.stride
        if isinstance(self.stride, int):
            tmp_stride = (stride, stride)

        if pad_mode == 'same':
            if (self.in_d % tmp_stride[0]) == 0:
                pad_along_d = max(self.dilation_torch[0] * (self.kernel_d - 1) + 1 - tmp_stride[0],
                                  0)
            else:
                pad_along_d = max(
                    self.dilation_torch[0] * (self.kernel_d - 1) + 1 - (self.in_d % tmp_stride[0]),
                    0)
            if self.in_h % tmp_stride[1] == 0:
                pad_along_height = max(
                    self.dilation_torch[0] * (self.kernel_h - 1) + 1 - tmp_stride[1], 0)
            else:
                pad_along_height = max(
                    self.dilation_torch[0] * (self.kernel_h - 1) + 1 - (self.in_h % tmp_stride[1]),
                    0)
            if self.in_w % tmp_stride[2] == 0:
                pad_along_width = max(
                    self.dilation_torch[1] * (self.kernel_w - 1) + 1 - tmp_stride[2], 0)
            else:
                pad_along_width = max(
                    self.dilation_torch[1] * (self.kernel_w - 1) + 1 - (self.in_w % tmp_stride[2]),
                    0)
            pad_top = pad_along_height // 2
            pad_bottom = pad_along_height - pad_top
            pad_left = pad_along_width // 2
            pad_right = pad_along_width - pad_left
            pad_head = pad_along_d // 2
            pad_tail = pad_along_d - pad_head
            self.padding_torch = [pad_tail, pad_right, pad_bottom]

    def forward_mindspore_impl(self):
        input_x = Tensor(self.input_np)
        weight = Tensor(self.weight)
        net = Conv3dnet(out_channel=self.out_channel, kernel_size=self.kernel_size, mode=self.mode,
                        pad_mode=self.pad_mode,
                        pad=self.pad, stride=self.stride,
                        dilation=self.dilation, group=self.group, data_format=self.data_format)

        net.set_train()
        out = net(input_x, weight)
        return out.asnumpy()

    def grad_mindspore_impl(self):
        input_x = Tensor(self.input_np)
        weight = Tensor(self.weight)
        self.output_grad_np = np.random.randn(*list(self.forward_mindspore_impl().shape)).astype(
            np.float16).astype(
            self.dtype)
        output_grad = Tensor(self.output_grad_np.astype(self.dtype))
        net = Conv3dnet(out_channel=self.out_channel, kernel_size=self.kernel_size, mode=self.mode,
                        pad_mode=self.pad_mode,
                        pad=self.pad, stride=self.stride,
                        dilation=self.dilation, group=self.group, data_format=self.data_format)
        grad_net = GradOfAllInputsAndParams(net)
        grad_net.set_train()
        out_grad = grad_net(input_x, weight, output_grad)
        return out_grad[0][0].asnumpy(), out_grad[0][1].asnumpy()

    def forward_pytorch_impl(self):
        inputa = torch.from_numpy(self.input_np.astype(np.float32))
        weight = torch.from_numpy(self.weight.astype(np.float32))

        if isinstance(self.pad, tuple) and len(self.pad1) == 6:

            torch_input = torch_f.pad(inputa, self.padding_torch)
            net = torch.nn.Conv3d(in_channels=self.in_c, out_channels=self.out_channel,
                                  kernel_size=self.kernel_size,
                                  stride=self.stride, padding=0,
                                  dilation=self.dilation_torch, groups=self.group, bias=False)
            net.register_parameter('weight', torch.nn.Parameter(weight))
            output = net(torch_input)


        else:
            net = torch.nn.Conv3d(in_channels=self.in_c, out_channels=self.out_channel, bias=False,
                                  kernel_size=self.kernel_size, stride=self.stride,
                                  padding=self.padding_torch,
                                  dilation=self.dilation_torch, groups=self.group)
            net.register_parameter('weight', torch.nn.Parameter(weight))
            output = net(inputa)
        return output.detach().numpy().astype(self.dtype)

    def grad_pytorch_impl(self):
        inputa = torch.from_numpy(self.input_np.copy().astype(np.float32))
        weight = torch.nn.Parameter(torch.from_numpy(self.weight.copy().astype(np.float32)))
        if isinstance(self.pad, tuple) and len(self.pad1) == 6:
            inputa.requires_grad = True
            inputa_py = torch_f.pad(inputa, self.padding_torch)
            net = torch.nn.Conv3d(in_channels=self.in_c, out_channels=self.out_channel,
                                  kernel_size=self.kernel_size,
                                  stride=self.stride, padding=0,
                                  dilation=self.dilation_torch, groups=self.group, bias=False)
            net.register_parameter('weight', weight)

            output = net(inputa_py)
            output_grad = torch.from_numpy(self.output_grad_np.copy().astype(np.float32))
            output.backward(gradient=output_grad)
        else:
            net = torch.nn.Conv3d(in_channels=self.in_c, out_channels=self.out_channel,
                                  kernel_size=self.kernel_size, stride=self.stride,
                                  padding=self.padding_torch,
                                  dilation=self.dilation_torch, groups=self.group, bias=False)
            net.register_parameter('weight', weight)

            inputa.requires_grad = True
            output = net(inputa)
            output_grad = torch.from_numpy(
                self.output_grad_np.copy().astype(np.float16).astype(np.float32))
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
        input_grad_mindspore = self.grad_mindspore_impl()
        input_grad_pytorch = self.grad_pytorch_impl()
        if self.dtype == np.float16:
            allclose_nparray(input_grad_mindspore[0], input_grad_pytorch[0], self.loss, self.loss)
            allclose_nparray(input_grad_mindspore[1], input_grad_pytorch[1], self.loss, self.loss)
        else:
            allclose_nparray(input_grad_mindspore[0], input_grad_pytorch[0], self.loss * 10,
                             self.loss * 10)
            allclose_nparray(input_grad_mindspore[1], input_grad_pytorch[1], self.loss * 10,
                             self.loss * 10)
