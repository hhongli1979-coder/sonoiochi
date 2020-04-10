# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""quantization"""

import numpy as np
import mindspore.nn as nn
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from mindspore.common.tensor import Tensor
from mindspore._checkparam import check_int_positive, check_bool, twice
from mindspore.nn.cell import Cell
from mindspore.nn.layer.conv import _Conv
from mindspore.nn.layer.activation import get_activation


class FakeQuantWithMinMax(Cell):
    r"""
    Aware Quantization training op. This OP provide Fake quantization observer
    data min and max function.

    Args:
        min_init (int, list): The dimension of channel or 1(layer). Default: 1.
        max_init (int, list): The dimension of channel or 1(layer). Default: 1.
        num_bits (int): Quantization number bit, support 4 and 8bit. Default: 8.
        ema (bool): Exponential Moving Average algorithm update min and max. Default: False.
        ema_decay (float): Exponential Moving Average algorithm parameter. Default: 0.9999.
        per_channel (bool): Quantization by layer or channel. Default: False.
        channel_size (int): Only support HCHW format, so the default channel size equal 1.
        quant_delay (int): Quantization delay parameters according by global step.

    Returns:
        Tensor, with the same type and shape as the input.
    """

    def __init__(self,
                 min_init=-6,
                 max_init=6,
                 num_bits=8,
                 ema=False,
                 ema_decay=0.999,
                 per_channel=False,
                 channel_size=1,
                 quant_delay=0,
                 symmetric=False,
                 narrow_range=False):
        super(FakeQuantWithMinMax, self).__init__()

        self.min_init = min_init
        self.num_bits = num_bits
        self.max_init = max_init
        self.ema = ema
        self.ema_decay = ema_decay
        self.per_channel = per_channel
        self.channel_size = channel_size
        self.quant_delay = quant_delay
        self.symmetric = symmetric
        self.narrow_range = narrow_range

        if per_channel:
            min_array = np.array([self.min_init for i in range(0, self.channel_size)]).astype(np.float32)
            max_array = np.array([self.max_init for i in range(0, self.channel_size)]).astype(np.float32)
            self.fake_quant_train = P.FakeQuantWithMinMaxPerChannel(num_bits=self.num_bits,
                                                                    ema=self.ema,
                                                                    ema_decay=self.ema_decay,
                                                                    quant_delay=self.quant_delay,
                                                                    symmetric=self.symmetric,
                                                                    narrow_range=self.narrow_range,
                                                                    training=True)
            self.fake_quant_infer = P.FakeQuantWithMinMaxPerChannel(num_bits=self.num_bits,
                                                                    ema=self.ema,
                                                                    ema_decay=ema_decay,
                                                                    quant_delay=quant_delay,
                                                                    symmetric=self.symmetric,
                                                                    narrow_range=self.narrow_range,
                                                                    training=False)
        else:
            min_array = np.array([min_init]).reshape(1).astype(np.float32)
            max_array = np.array([max_init]).reshape(1).astype(np.float32)
            self.fake_quant_train = P.FakeQuantWithMinMax(num_bits=self.num_bits,
                                                          ema=self.ema,
                                                          ema_decay=self.ema_decay,
                                                          quant_delay=self.quant_delay,
                                                          symmetric=self.symmetric,
                                                          narrow_range=self.narrow_range,
                                                          training=True)
            self.fake_quant_infer = P.FakeQuantWithMinMax(num_bits=self.num_bits,
                                                          ema=self.ema,
                                                          ema_decay=ema_decay,
                                                          quant_delay=quant_delay,
                                                          symmetric=self.symmetric,
                                                          narrow_range=self.narrow_range,
                                                          training=False)

        self.min = Parameter(Tensor(min_array), name='quant_min', requires_grad=False)
        self.max = Parameter(Tensor(max_array), name='quant_max', requires_grad=False)

    def extend_repr(self):
        s = 'min_init={}, max_init={}, ema={}, ema_decay={},  per_channel={}, channel_size={}, quant_delay={}'.format(
            self.min_init, self.max_init, self.ema, self.ema_decay, self.per_channel, self.channel_size,
            self.quant_delay)
        return s

    def construct(self, x):
        if self.training:
            out = self.fake_quant_train(x, self.min, self.max)
        else:
            out = self.fake_quant_infer(x, self.min, self.max)
        return out


class HardSwishQuant(Cell):
    r"""
    HardSwish activation function.

    Applies the HardSwish function element-wise.

    HardSwish is defined as: :math:`hard-swish(x)= x * relu(x + 3) / 6`, where x is an element of an
    channel of the input.

    Args:
        channel (int): The dimension of input. Default: 1.
        add_parameter (float): The initial value of add parameter. Default: 3.0.
        mul_parameter (float): The initial value of mul parameter. Default: 0.16666667

    Returns:
        Tensor, with the same type and shape as the input.
    """

    def __init__(self, add_parameter=3.0, mul_parameter=0.16666667):
        super(HardSwishQuant, self).__init__()
        self.add_const = Tensor(np.array([add_parameter]).reshape(1).astype(np.float32))
        self.mul_const = Tensor(np.array([mul_parameter]).reshape(1).astype(np.float32))
        self.add = P.TensorAdd()
        self.mul = P.Mul()
        self.relu = P.ReLU()

        self.fake_1 = FakeQuantWithMinMax(min_init=0, max_init=6, ema=True, quant_delay=0)
        self.fake_2 = FakeQuantWithMinMax(min_init=-6, max_init=6, ema=True, quant_delay=0)

    def construct(self, x):
        x1 = self.add(x, self.add_const)
        x1 = self.relu(x1)
        x1 = self.fake_1(x1)
        x1 = self.mul(x, x1)
        x1 = self.fake_2(x1)
        x1 = self.mul(x1, self.mul_const)
        x1 = self.fake_2(x1)
        return x1


class Conv2dBatchNormQuant(Cell):
    r"""
    2D convolution layer.

    Applies a 2D convolution over an input tensor which is typically of shape :math:`(N, C_{in}, H_{in}, W_{in})`,
    where :math:`N` is batch size and :math:`C_{in}` is channel number. For each batch of shape
    :math:`(C_{in}, H_{in}, W_{in})`, the formula is defined as:

    Returns:
        Tensor, output tensor.

    Inputs:
        - **input** (Tensor) - Tensor of shape :math:`(N, C_{in}, H_{in}, W_{in})`.

    Outputs:
        Tensor of shape :math:`(N, C_{out}, H_{out}, W_{out})`.
    """

    def __init__(self,
                 inp,
                 oup,
                 kernel_size,
                 stride,
                 pad_mode,
                 padding=0,
                 eps=1e-5,
                 momentum=0.9,
                 weight_init=None,
                 beta_init=None,
                 gamma_init=None,
                 mean_init=None,
                 var_init=None,
                 group=1,
                 quant_delay=0,
                 freeze_bn=100000,
                 fake=True,
                 num_bits=8,
                 per_channel=False):
        super(Conv2dBatchNormQuant, self).__init__()
        self.stride = stride
        self.conv = P.Conv2D(out_channel=oup,
                             kernel_size=kernel_size,
                             mode=1,
                             pad_mode=pad_mode,
                             pad=padding,
                             stride=stride,
                             dilation=1,
                             group=group)
        self.fake = fake
        self.freeze_bn = freeze_bn
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if weight_init is None:
            self.weight = Parameter(initializer('normal', [oup, inp // group, *kernel_size]), name='weight')
        else:
            self.weight = Parameter(weight_init, name='weight')
        self.fake_quant_weight = nn.FakeQuantWithMinMax(min_init=-6,
                                                        max_init=6,
                                                        ema=False,
                                                        num_bits=num_bits,
                                                        quant_delay=quant_delay,
                                                        per_channel=per_channel,
                                                        channel_size=oup)
        if gamma_init is None:
            self.gamma = Parameter(initializer('ones', [
                oup,
            ]), name='gamma')
        else:
            self.gamma = Parameter(gamma_init, name='gamma')
        if beta_init is None:
            self.beta = Parameter(initializer('zeros', [
                oup,
            ]), name='beta')
        else:
            self.beta = Parameter(beta_init, name='beta')
        if mean_init is None:
            self.moving_mean = Parameter(initializer('zeros', [
                oup,
            ]), name='moving_mean', requires_grad=False)
        else:
            self.moving_mean = Parameter(mean_init, name='moving_mean', requires_grad=False)
        if var_init is None:
            self.moving_variance = Parameter(initializer('ones', [
                oup,
            ]), name='moving_variance', requires_grad=False)
        else:
            self.moving_variance = Parameter(var_init, name='moving_variance', requires_grad=False)

        self.step = Parameter(initializer('normal', [1], dtype=mstype.int32), name='step', requires_grad=False)
        self.batchnorm_fold_train = P.BatchNormFold(epsilon=eps,
                                                    momentum=momentum,
                                                    is_training=True,
                                                    freeze_bn=freeze_bn)
        self.batchnorm_fold_infer = P.BatchNormFold(epsilon=eps,
                                                    momentum=momentum,
                                                    is_training=False,
                                                    freeze_bn=freeze_bn)
        self.correct_mul = P.CorrectionMul()
        self.relu = P.ReLU()
        self.batchnorm_fold2 = P.BatchNormFold2(freeze_bn=freeze_bn)
        self.batchnorm_fold2_infer = P.BatchNormFold2(freeze_bn=0)
        self.one = Tensor(1, mstype.int32)
        self.assignadd = P.AssignAdd()

    def extend_repr(self):
        s = 'fake={}, freeze_bn={}'.format(self.fake, self.freeze_bn)
        return s

    def construct(self, x):
        if self.training:
            beta = self.beta
            gamma = self.gamma
            gmean = self.moving_mean
            gvar = self.moving_variance
            step = self.step
            out_conv = self.conv(x, self.weight)
            batch_mean, batch_std, running_mean, running_std = self.batchnorm_fold_train(out_conv, gmean, gvar, step)
            # BN fold1
            weight = self.correct_mul(self.weight, gamma, running_std)
            if self.fake:
                weight = self.fake_quant_weight(weight)
            out = self.conv(x, weight)
            # BN fold2
            out = self.batchnorm_fold2(out, beta, gamma, batch_std, batch_mean, running_std, running_mean, step)
            F.control_depend(out, self.assignadd(self.step, self.one))
        else:
            step = self.step
            out_conv = self.conv(x, self.weight)
            batch_mean, batch_std, running_mean, running_std = self.batchnorm_fold_infer(
                out_conv, self.moving_mean, self.moving_variance, step)
            weight = self.correct_mul(self.weight, self.gamma, running_std)
            if self.fake:
                weight = self.fake_quant_weight(weight)
            out = self.conv(x, weight)
            out = self.batchnorm_fold2_infer(out, self.beta, self.gamma, batch_std, batch_mean, running_std,
                                             running_mean, step)
        return out


class ReLUQuant(Cell):
    r"""
    ReLUQuant activation function.

    Add Fake Quant OP after Relu OP.
    """

    def __init__(self, num_bits=8, quant_delay=0):
        super(ReLUQuant, self).__init__()
        self.fake_quant_act = nn.FakeQuantWithMinMax(min_init=0,
                                                     max_init=6,
                                                     num_bits=num_bits,
                                                     quant_delay=quant_delay,
                                                     ema=True)
        self.relu = P.ReLU()

    def construct(self, x):
        x = self.relu(x)
        x = self.fake_quant_act(x)
        return x


class ReLU6Quant(Cell):
    r"""
    ReLU6Quant activation function.

    Add Fake Quant OP after Relu6. Not Recommand to used these cell for Fake Quant Op
    Will climp the max range of the activation and the relu6 do the same operation.
    """

    def __init__(self, num_bits=8, quant_delay=0):
        super(ReLU6Quant, self).__init__()
        self.fake_quant_act = nn.FakeQuantWithMinMax(min_init=0,
                                                     max_init=6,
                                                     num_bits=num_bits,
                                                     quant_delay=quant_delay,
                                                     ema=True)
        self.relu6 = P.ReLU6()

    def construct(self, x):
        x = self.relu6(x)
        x = self.fake_quant_act(x)
        return x


class TensorAddQuant(Cell):
    r"""
    Add Fake Quant OP after TensorAdd OP.
    """

    def __init__(self, quant_delay=0):
        super(TensorAddQuant, self).__init__()
        self.fake_quant_act = nn.FakeQuantWithMinMax(min_init=-6, max_init=6, quant_delay=quant_delay, ema=True)
        self.add = P.TensorAdd()

    def construct(self, x1, x2):
        x = self.add(x1, x2)
        x = self.fake_quant_act(x)
        return x


class Conv2dQuant(_Conv):
    r"""
    2D convolution layer.

    Applies a 2D convolution over an input tensor which is typically of shape :math:`(N, C_{in}, H_{in}, W_{in})`,
    where :math:`N` is batch size and :math:`C_{in}` is channel number. For each batch of shape
    :math:`(C_{in}, H_{in}, W_{in})`, the formula is defined as:

    Returns:
        Tensor, output tensor.

    Inputs:
        - **input** (Tensor) - Tensor of shape :math:`(N, C_{in}, H_{in}, W_{in})`.

    Outputs:
        Tensor of shape :math:`(N, C_{out}, H_{out}, W_{out})`.
    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 num_bits=8,
                 pad_mode='same',
                 padding=0,
                 dilation=1,
                 group=1,
                 has_bias=False,
                 weight_init='normal',
                 bias_init='zeros',
                 quant_delay=0,
                 per_channel=False):
        kernel_size = twice(kernel_size)
        super(Conv2dQuant, self).__init__(in_channels, out_channels, kernel_size, stride, pad_mode, padding, dilation,
                                          group, has_bias, weight_init, bias_init)
        self.conv2d = P.Conv2D(out_channel=self.out_channels, kernel_size=self.kernel_size, mode=1,
                               pad_mode=self.pad_mode, pad=self.padding, stride=self.stride, dilation=self.dilation,
                               group=self.group)
        self.bias_add = P.BiasAdd()
        if pad_mode not in ('valid', 'same', 'pad'):
            raise ValueError('Attr \'pad_mode\' of \'Conv2d\' Op passed '
                             + str(pad_mode) + ', should be one of values in \'valid\', \'same\', \'pad\'.')
        self.fake_quant_weight = nn.FakeQuantWithMinMax(min_init=-6,
                                                        max_init=6,
                                                        ema=False,
                                                        num_bits=num_bits,
                                                        quant_delay=quant_delay,
                                                        per_channel=per_channel,
                                                        channel_size=out_channels)

    def construct(self, x):
        weight_q = self.fake_quant_weight(self.weight)
        out = self.conv2d(x, weight_q)
        if self.has_bias:
            return self.bias_add(out, self.bias)
        return out


class DenseQuant(Cell):
    r"""
    The fully connected layer.

    This layer implements the operation as:
    :math:`\text{outputs} = \text{activation}(\text{inputs} * \text{kernel} + \text{bias})`.

    The activation is the activation function passed as the activation
    argument (if not None), kernel is a weights matrix with the same data type as the
    inputs created by the layer, and bias is a bias vector with the same data type
    as the inputs created by the layer (only if has_bias is True).

    Args:
        in_channels (int): The dimension of the input space.
        out_channels (int): The dimension of the output space.
        weight_init (Union[Tensor, str, Initializer, numbers.Number]): The trainable weight_init parameter. The dtype
            is same as input x. The values of str refer to the function `initializer`. Default: 'normal'.
        bias_init (Union[Tensor, str, Initializer, numbers.Number]): The trainable bias_init parameter. The dtype is
            same as input x. The values of str refer to the function `initializer`. Default: 'zeros'.
        has_bias (bool): Specifies whether the layer uses a bias vector. Default: True.
        activation (str): Regularizer function applied to the output of the layer, eg. 'relu'. Default: None.

    Returns:
        Tensor, output tensor.

    Inputs:
        - **input** (Tensor) - Tensor of shape :math:`(N, C_{in})`.

    Outputs:
        Tensor of shape :math:`(N, C_{out})`.
    """

    def __init__(
            self,
            in_channels,
            out_channels,
            weight_init='normal',
            bias_init='zeros',
            has_bias=True,
            activation=None,
            num_bits=8,
            quant_delay=0,
            per_channel=False,
    ):
        super(DenseQuant, self).__init__()
        self.in_channels = check_int_positive(in_channels)
        self.out_channels = check_int_positive(out_channels)
        self.has_bias = check_bool(has_bias)

        if isinstance(weight_init, Tensor):
            if weight_init.dim() != 2 or weight_init.shape()[0] != out_channels or \
                    weight_init.shape()[1] != in_channels:
                raise ValueError("weight_init shape error")

        self.weight = Parameter(initializer(weight_init, [out_channels, in_channels]), name="weight")

        if self.has_bias:
            if isinstance(bias_init, Tensor):
                if bias_init.dim() != 1 or bias_init.shape()[0] != out_channels:
                    raise ValueError("bias_init shape error")

            self.bias = Parameter(initializer(bias_init, [out_channels]), name="bias")

        self.matmul = P.MatMul(transpose_b=True)
        self.bias_add = P.BiasAdd()

        self.activation = get_activation(activation)
        self.activation_flag = self.activation is not None
        self.fake_quant_weight = nn.FakeQuantWithMinMax(min_init=-6,
                                                        max_init=6,
                                                        ema=False,
                                                        num_bits=num_bits,
                                                        quant_delay=quant_delay,
                                                        per_channel=per_channel,
                                                        channel_size=out_channels)

    def set_strategy(self, strategy):
        self.matmul.set_strategy(strategy)
        return self

    def construct(self, x):
        """Use operators to construct to Dense layer."""
        if self.has_bias:
            output = self.fake_quant_weight(self.weight)
            output = self.matmul(x, output)
            output = self.bias_add(output, self.bias)
        else:
            output = self.fake_quant_weight(self.weight)
            output = self.matmul(x, output)

        if self.activation_flag:
            return self.activation(output)
        return output

    def extend_repr(self):
        """A pretty print for Dense layer."""
        str_info = 'in_channels={}, out_channels={}, weight={}, has_bias={}'.format(
            self.in_channels, self.out_channels, self.weight, self.has_bias)
        if self.has_bias:
            str_info = str_info + ', bias={}'.format(self.bias)
        if self.activation_flag:
            str_info = str_info + ', activation={}'.format(self.activation)

        return str_info
