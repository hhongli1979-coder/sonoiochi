# Copyright 2023 Huawei Technologies Co., Ltd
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
"""convbn"""

import numbers
from typing import Callable, Tuple, Union, Optional
from mindspore import ops as P
from mindspore.common.tensor import Tensor
from mindspore.nn.cell import Cell
from mindspore.nn.layer.conv import Conv1d, Conv2d
from mindspore.nn.layer.normalization import BatchNorm2d
from mindspore.common.initializer import Initializer, initializer
from mindspore.common.parameter import Parameter

__all__ = ['ConvBn1d', 'ConvBn2d']


class _ConvBn(Cell):
    """
    Applies a N-D convolution and batch norm combo over an input signal composed of several input planes.
    """

    rsqrt: P.Primitive = P.Rsqrt()

    def __init__(self,
                 conv_fn: Callable,
                 conv: Cell,
                 bn: Cell,
                 stride: Tuple[int, ...],
                 pad_mode: str,
                 padding: Tuple[int, ...],
                 dilation: Tuple[int, ...],
                 group: int,
                 has_bias: bool,
                 weight_init: Union[Tensor, str, Initializer, numbers.Number] = 'normal',
                 bias_init: Union[Tensor, str, Initializer, numbers.Number] = 'zeros',
                 use_batch_statistics: Optional[bool] = None) -> None:
        super(_ConvBn, self).__init__()
        self.conv = conv
        self.bn = bn
        self.stride = stride
        self.pad_mode = pad_mode
        self.padding = padding
        self.dilation = dilation
        self.group = group
        self.has_bias = has_bias
        self.conv_fn = conv_fn
        self.use_batch_statistics = use_batch_statistics
        self.fused_weight = Parameter(
            initializer(weight_init, self.conv.weight.shape),
            name='fused_weight',
            requires_grad=False
        )
        self.fused_bias = Parameter(
            initializer(bias_init, self.bn.beta.shape),
            name='fused_bias',
            requires_grad=False
        )

    def construct(self, x: Tensor) -> Tensor:
        if  (self.use_batch_statistics is None and self.training) or self.use_batch_statistics:
            x = self.conv(x)
            x = self.bn(x)
        else:
            x = self.conv_fn(
                x,
                self.fused_weight,
                pad_mode=self.pad_mode,
                padding=self.padding,
                stride=self.stride,
                dilation=self.dilation,
                group=self.group
            )
            x = P.bias_add(x, self.fused_bias)
        return x

    def add_flags_recursive(self, **flags) -> Cell:
        super(_ConvBn, self).add_flags_recursive(**flags)
        train_mode = flags.get('training', None)
        if train_mode is not None and not train_mode:
            bn_gamma = self.bn.gamma * _ConvBn.rsqrt(self.bn.moving_variance + self.bn.eps)
            fused_bias = self.bn.beta - bn_gamma * self.bn.moving_mean
            if self.has_bias:
                fused_bias += bn_gamma * self.conv.bias
            while len(bn_gamma.shape) < len(self.conv.weight.shape):
                bn_gamma = P.expand_dims(bn_gamma, -1)
            bn_gamma = P.broadcast_to(bn_gamma, self.conv.weight.shape)
            fused_weight = self.conv.weight * bn_gamma
            self.fused_weight = fused_weight
            self.fused_bias = fused_bias
        return self


class ConvBn2d(_ConvBn):
    r"""
    Calculates the 2D Convolution - BatchNorm combo on the input tensor.
    It is an effective fusion that is performed to reduce inference time and
    required buffer space with no accuracy drop. It can be substituted with
    a single convolution that has new parameters based on the initial
    parameters of the Convolution and Batch Normalization.

    1. Convolution for the tensor of each batch has a shape that is :math:`(C_{in}, H_{in}, W_{in})`,
    the formula is defined as:

    .. math::

        \text{out}(N_i, C_{\text{out}_j}) = \text{bias}(C_{\text{out}_j}) +
        \sum_{k = 0}^{C_{in} - 1} \text{ccor}({\text{weight}(C_{\text{out}_j}, k), \text{X}(N_i, k)})

    where :math:`ccor` is the `cross-correlation <https://en.wikipedia.org/wiki/Cross-correlation>`_,
    :math:`C_{in}` is the channel number of the input, :math:`out_{j}` corresponds to the :math:`j`-th channel of
    the output and :math:`j` is in the range of :math:`[0, C_{out}-1]`. :math:`\text{weight}(C_{\text{out}_j}, k)`
    is a convolution kernel slice with shape :math:`(\text{kernel_size[0]}, \text{kernel_size[1]})`,
    where :math:`\text{kernel_size[0]}` and :math:`\text{kernel_size[1]}` are the height and width of the convolution
    kernel respectively. :math:`\text{bias}` is the bias parameter and :math:`\text{X}` is the input tensor.
    In this case, `data_format` of the input tensor is 'NCHW' and the shape of full convolution kernel is
    :math:`(C_{out}, C_{in} / \text{group}, \text{kernel_size[0]}, \text{kernel_size[1]})`,
    where `group` is the number of groups to split the input `x` in the channel dimension. If `data_format` of the
    input tensor is 'NHWC', the shape of full convolution kernel will be
    :math:`(C_{out}, \text{kernel_size[0]}, \text{kernel_size[1]}), C_{in} / \text{group}`.

    For more details, please refers to the paper `Gradient Based Learning Applied to Document
    Recognition <http://vision.stanford.edu/cs598_spring07/papers/Lecun98.pdf>`_.

    2. Batch Normalization is widely used in convolutional networks. This layer
    applies Batch Normalization over a 4D input (a mini-batch of 2D inputs with
    additional channel dimension) to avoid internal covariate shift as described
    in the paper `Batch Normalization: Accelerating Deep Network Training by
    Reducing Internal Covariate Shift <https://arxiv.org/abs/1502.03167>`_. It
    rescales and recenters the feature using a mini-batch of data and
    the learned parameters which can be described in the following formula.

    .. math::
        y = \frac{x - \mathrm{E}[x]}{\sqrt{\mathrm{Var}[x] + \epsilon}} * \gamma + \beta

    3. The fusion formulas are:

    .. math ::

        w_{cbn}  = \frac{\gamma * w_{conv}}{\sqrt{\mathrm{Var}[x] + \epsilon}}\\
        b_{cbn} = \frac{\gamma *(b_{conv} - \mathrm{E}[x]) }{\sqrt{\mathrm{Var}[x] + \epsilon}} + \beta

    where :math: `\mathrm{E}[x]` is pre-defined batchnorm running mean parameter and
    `\mathrm{Var}[x]` is pre-defined batchnorm running variance parameter, `\text{weight}_{cbn}`
    is a weight of the fused output convolution and `\text{bias}_{cbn}` is its bias.

    Note:

        1. On Ascend platform, only group convolution in depthwise convolution scenarios is supported.
        That is, when `group>1`, condition `in\_channels` = `out\_channels` = `group` must be satisfied.

        2. The implementation of BatchNorm is different in graph mode and pynative mode, therefore that mode can not be
        changed after net was initialized.
        Note that the formula for updating the :math:`moving\_mean` and :math:`moving\_var` is

        .. math::
            \text{moving_mean}=\text{moving_mean*momentum}+μ_β\text{*(1−momentum)}\\
            \text{moving_var}=\text{moving_var*momentum}+σ^2_β\text{*(1−momentum)}

        where :math:`moving\_mean` is the updated mean, :math:`moving\_var` is the updated variance,
        :math:`μ_β, σ^2_β` are the observed value (mean and variance) of each batch of data.

    Args:
        in_channels (int): The channel number of the input tensor of the Conv2d layer.
        out_channels (int): The channel number of the output tensor of the Conv2d layer.
        kernel_size (Union[int, tuple[int]]): Specifies the height and width of the 2D convolution kernel.
            The data type is an integer or a tuple of two integers. An integer represents the height
            and width of the convolution kernel. A tuple of two integers represents the height
            and width of the convolution kernel respectively.
        stride (Union[int, tuple[int]]): The movement stride of the 2D convolution kernel.
            The data type is an integer or a tuple of two integers. An integer represents the movement step size
            in both height and width directions. A tuple of two integers represents the movement step size in the height
            and width directions respectively. Default: ``1`` .
        pad_mode (str): Specifies padding mode. The optional values are
            ``"same"`` , ``"valid"`` , ``"pad"`` . Default: ``"same"`` .

            - ``"same"``: The width of the output is the same as the value of the input divided by `stride`.
              If this mode is set, the value of `padding` must be 0.

            - ``"valid"``: Returns a valid calculated output without padding. Excess pixels that do not satisfy the
              calculation will be discarded. If this mode is set, the value of `padding` must be 0.

            - ``"pad"``: Pads the input. Padding `padding` size of zero on both sides of the input.
              If this mode is set, the value of `padding` must be greater than or equal to 0.

        padding (Union[int, tuple[int]]): The number of padding on the height and width directions of the input.
            The data type is an integer or a tuple of four integers. If `padding` is an integer,
            then the top, bottom, left, and right padding are all equal to `padding`.
            If `padding` is a tuple of 4 integers, then the top, bottom, left, and right padding
            is equal to `padding[0]`, `padding[1]`, `padding[2]`, and `padding[3]` respectively.
            The value should be greater than or equal to 0. Default: ``0`` .
        dilation (Union[int, tuple[int]]): Dilation size of 2D convolution kernel.
            The data type is an integer or a tuple of two integers. If :math:`k > 1`, the kernel is sampled
            every `k` elements. The value of `k` on the height and width directions is in range of [1, H]
            and [1, W] respectively. Default: ``1`` .
        group (int): Splits filter into groups, `in_channels` and `out_channels` must be
            divisible by `group`. If the group is equal to `in_channels` and `out_channels`,
            this 2D convolution layer also can be called 2D depthwise convolution layer. Default: ``1`` .
        has_bias (bool): Whether the Conv2d layer has a bias parameter. Default: ``False`` .
        transposed (bool) Whether the Conv2d layer is transposed. Default: ``False``,
        eps (float): :math:`\epsilon` added to the denominator for numerical stability. Default: ``1e-5`` .
        momentum (float): A floating hyperparameter of the momentum for the
            running_mean and running_var computation. Default: ``0.9`` .
        affine (bool): A bool value. When set to ``True`` , :math:`\gamma` and :math:`\beta` can be learned.
            Default: ``True`` .
        gamma_init (Union[Tensor, str, Initializer, numbers.Number]): Initializer for the :math:`\gamma` weight.
            The values of str refer to the function `initializer` including ``'zeros'`` , ``'ones'`` , etc.
            Default: ``'ones'`` .
        beta_init (Union[Tensor, str, Initializer, numbers.Number]): Initializer for the :math:`\beta` weight.
            The values of str refer to the function `initializer` including ``'zeros'`` , ``'ones'`` , etc.
            Default: ``'zeros'`` .
        moving_mean_init (Union[Tensor, str, Initializer, numbers.Number]): Initializer for the moving mean.
            The values of str refer to the function `initializer` including ``'zeros'`` , ``'ones'`` , etc.
            Default: ``'zeros'`` .
        moving_var_init (Union[Tensor, str, Initializer, numbers.Number]): Initializer for the moving variance.
            The values of str refer to the function `initializer` including ``'zeros'`` , ``'ones'`` , etc.
            Default: ``'ones'`` .
        use_batch_statistics (bool):

            - If ``True`` , use the mean value and variance value of current batch data and track running mean
              and running variance.
            - If ``False`` , use the mean value and variance value of specified value, and not track statistical value.
            - If ``None`` , the use_batch_statistics is automatically set to ``true`` or ``false`` according to the
              training and evaluation mode. During training, the parameter is set to true, and during evaluation, the
              parameter is set to false. Default: ``None`` .
        weight_init (Union[Tensor, str, Initializer, numbers.Number]): Initialization method of weight parameter.
            It can be a Tensor, a string, an Initializer or a numbers.Number. When a string is specified,
            values from ``'TruncatedNormal'`` , ``'Normal'`` , ``'Uniform'`` , ``'HeUniform'`` and ``'XavierUniform'``
            distributions as well as constant ``'One'`` and ``'Zero'`` distributions are possible. Alias
            ``'xavier_uniform'`` , ``'he_uniform'`` , ``'ones'`` and ``'zeros'`` are acceptable. Uppercase and
            lowercase are both acceptable. Refer to the values of Initializer for more details. Default: ``'normal'`` .
        bias_init (Union[Tensor, str, Initializer, numbers.Number]): Initialization method of bias parameter.
            Available initialization methods are the same as 'weight_init'. Refer to the values of
            Initializer for more details. Default: ``'zeros'`` .
        data_format (str): The optional value for data format, is ``'NHWC'`` or ``'NCHW'`` .
            Default: ``'NCHW'`` .

    Inputs:
        - **x** (Tensor) - Tensor of shape :math:`(N, C_{in}, H_{in}, W_{in})` \
          or :math:`(N, H_{in}, W_{in}, C_{in})`.

    Outputs:
        Tensor of shape :math:`(N, C_{out}, H_{out}, W_{out})` or :math:`(N, H_{out}, W_{out}, C_{out})`.

        pad_mode is ``'same'``:

        .. math::
            \begin{array}{ll} \\
                H_{out} ＝ \left \lceil{\frac{H_{in}}{\text{stride[0]}}} \right \rceil \\
                W_{out} ＝ \left \lceil{\frac{W_{in}}{\text{stride[1]}}} \right \rceil \\
            \end{array}

        pad_mode is ``'valid'``:

        .. math::
            \begin{array}{ll} \\
                H_{out} ＝ \left \lceil{\frac{H_{in} - \text{dilation[0]} \times (\text{kernel_size[0]} - 1) }
                {\text{stride[0]}}} \right \rceil \\
                W_{out} ＝ \left \lceil{\frac{W_{in} - \text{dilation[1]} \times (\text{kernel_size[1]} - 1) }
                {\text{stride[1]}}} \right \rceil \\
            \end{array}

        pad_mode is ``'pad'``:

        .. math::
            \begin{array}{ll} \\
                H_{out} ＝ \left \lfloor{\frac{H_{in} + padding[0] + padding[1] - (\text{kernel_size[0]} - 1) \times
                \text{dilation[0]} - 1 }{\text{stride[0]}} + 1} \right \rfloor \\
                W_{out} ＝ \left \lfloor{\frac{W_{in} + padding[2] + padding[3] - (\text{kernel_size[1]} - 1) \times
                \text{dilation[1]} - 1 }{\text{stride[1]}} + 1} \right \rfloor \\
            \end{array}

    Raises:
        TypeError: If `in_channels`, `out_channels` or `group` is not an int.
        TypeError: If `kernel_size`, `stride`, `padding` or `dilation` is neither an int not a tuple.
        TypeError: If `eps` is not a float.
        ValueError: If `momentum` is not in range [0, 1].
        ValueError: If `in_channels`, `out_channels`, `kernel_size`, `stride` or `dilation` is less than 1.
        ValueError: If `padding` is less than 0.
        ValueError: If `pad_mode` is not one of 'same', 'valid', 'pad'.
        ValueError: If `padding` is a tuple whose length is not equal to 4.
        ValueError: If `pad_mode` is not equal to 'pad' and `padding` is not equal to (0, 0, 0, 0).
        ValueError: If `data_format` is neither 'NCHW' not 'NHWC'.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Example:
        >>> net = nn.ConvBn2d(120, 240, 4, has_bias=False, weight_init='normal')
        >>> x = Tensor(np.ones([1, 120, 1024, 640]), mindspore.float32)
        >>> output = net(x).shape
        >>> print(output)
        (1, 240, 1024, 640)
    """
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: Union[int, Tuple[int, int]],
                 stride: Union[int, Tuple[int, int]] = 1,
                 pad_mode: str = 'valid',
                 padding: Union[int, Tuple[int, int, int, int]] = 0,
                 dilation: Union[int, Tuple[int, int]] = 1,
                 group: int = 1,
                 has_bias: bool = True,
                 transposed: bool = False,
                 eps: float = 1e-5,
                 momentum: float = 0.9,
                 affine: bool = True,
                 weight_init: Union[Tensor, str, Initializer, numbers.Number] = 'normal',
                 bias_init: Union[Tensor, str, Initializer, numbers.Number] = 'zeros',
                 gamma_init: Union[Tensor, str, Initializer, numbers.Number] = 'ones',
                 beta_init: Union[Tensor, str, Initializer, numbers.Number] = 'zeros',
                 moving_mean_init: Union[Tensor, str, Initializer, numbers.Number] = 'zeros',
                 moving_var_init: Union[Tensor, str, Initializer, numbers.Number] = 'ones',
                 use_batch_statistics: Optional[bool] = None,
                 data_format: str = 'NCHW') -> None:

        conv = Conv2d(
            in_channels, out_channels, kernel_size, stride, pad_mode, padding, dilation, group,
            has_bias, weight_init, bias_init, data_format=data_format
        )
        bn = BatchNorm2d(
            out_channels, eps, momentum, affine, gamma_init, beta_init,
            moving_mean_init, moving_var_init, use_batch_statistics, data_format=data_format
        )
        super(ConvBn2d, self).__init__(
            P.conv2d, conv, bn, stride, pad_mode, padding, dilation, group, has_bias,
            weight_init, bias_init, use_batch_statistics
        )


class _BatchNorm1d(BatchNorm2d):
    """Applies Batch Normalization for 1D tensor"""
    def __init__(self,
                 num_features: int,
                 eps: float = 1e-5,
                 momentum: float = 0.9,
                 affine: bool = True,
                 gamma_init: Union[Tensor, str, Initializer, numbers.Number] = 'ones',
                 beta_init: Union[Tensor, str, Initializer, numbers.Number] = 'zeros',
                 moving_mean_init: Union[Tensor, str, Initializer, numbers.Number] = 'zeros',
                 moving_var_init: Union[Tensor, str, Initializer, numbers.Number] = 'ones',
                 use_batch_statistics: Optional[bool] = None):

        super(_BatchNorm1d, self).__init__(
            num_features, eps, momentum, affine,
            gamma_init, beta_init, moving_mean_init, moving_var_init,
            use_batch_statistics, data_format='NCHW'
        )

    def construct(self, x: Tensor) -> Tensor:
        x = P.expand_dims(x, axis=-2)
        x = super(_BatchNorm1d, self).construct(x)
        x = P.squeeze(x, axis=-2)
        return x


class ConvBn1d(_ConvBn):
    r"""
    Calculates the 1D Convolution - BatchNorm combo on the input tensor.
    It is an effective fusion that is performed to reduce inference time and
    required buffer space with no accuracy drop. It can be substituted with
    a single convolution that has new parameters based on the initial
    parameters of the Convolution and Batch Normalization.

    1. Convolution for the tensor has a shape that is typically :math:`(N, C_{in}, L_{in})`,
    where :math:`N` is batch size, :math:`C_{in}` is a number of channels and :math:`L_{in}` is a length of sequence.
    For the tensor of each batch, its shape is :math:`(C_{in}, L_{in})`, and the formula is defined as:

    .. math::

        \text{out}(N_i, C_{\text{out}_j}) = \text{bias}(C_{\text{out}_j}) +
        \sum_{k = 0}^{C_{in} - 1} \text{ccor}({\text{weight}(C_{\text{out}_j}, k), \text{X}(N_i, k)})

    where :math:`ccor` is the `cross-correlation <https://en.wikipedia.org/wiki/Cross-correlation>`_,
    :math:`C_{in}` is the channel number of the input, :math:`out_{j}` corresponds to the :math:`j`-th channel of
    the output and :math:`j` is in the range of :math:`[0, C_{out}-1]`. :math:`\text{weight}(C_{\text{out}_j}, k)`
    is a convolution kernel slice with shape :math:`\text{kernel_size}`, where :math:`\text{kernel_size}`
    is the width of the convolution kernel. :math:`\text{bias}` is the bias parameter,
    and :math:`\text{X}` is the input tensor. The shape of full convolution kernel is
    :math:`(C_{out}, C_{in} / \text{group}, \text{kernel_size})`,
    where `group` is the number of groups to split the input `x` in the channel dimension.

    For more details, please refers to the paper `Gradient Based Learning Applied to Document
    Recognition <http://vision.stanford.edu/cs598_spring07/papers/Lecun98.pdf>`_.

    2. Batch Normalization is widely used in convolutional networks. This layer
    applies Batch Normalization over a 2D or 3D input (a mini-batch of 1D or 2D inputs) to
    reduce internal covariate shift. Batch Normalization is widely used in convolutional networks.
    For the setailed contents, refer to `Batch Normalization: Accelerating Deep Network Training by
    Reducing Internal Covariate Shift <https://arxiv.org/abs/1502.03167>`_. It
    rescales and recenters the feature using a mini-batch of data and
    the learned parameters which can be described in the following formula.

    .. math::
        y = \frac{x - \mathrm{E}[x]}{\sqrt{\mathrm{Var}[x] + \epsilon}} * \gamma + \beta

    3. The fusion formulas are:

    .. math ::

        w_{cbn}  = \frac{\gamma * w_{conv}}{\sqrt{\mathrm{Var}[x] + \epsilon}}\\
        b_{cbn} = \frac{\gamma *(b_{conv} - \mathrm{E}[x]) }{\sqrt{\mathrm{Var}[x] + \epsilon}} + \beta

    where :math: `\mathrm{E}[x]` is pre-defined batchnorm running mean parameter and
    `\mathrm{Var}[x]` is pre-defined batchnorm running variance parameter, `\text{weight}_{cbn}`
    is a weight of the fused output convolution and `\text{bias}_{cbn}` is its bias.

    Note:
        The implementation of BatchNorm is different in graph mode and pynative mode, therefore the mode is not
        recommended to be changed after net was initialized.

    Args:
        in_channels (int): The channel number of the input tensor of the Conv1d layer.
        out_channels (int): The channel number of the output tensor of the Conv1d layer.
        kernel_size (int): Specifies the width of the 1D convolution kernel.
        stride (int): The movement stride of the 1D convolution kernel. Default: ``1`` .
        pad_mode (str): Specifies padding mode. The optional values are
            ``"same"`` , ``"valid"`` , ``"pad"`` . Default: ``"same"`` .

            - ``"same"``: The width of the output is the same as the value of the input divided by `stride`.
              If this mode is set, the value of `padding` must be 0.

            - ``"valid"``: Returns a valid calculated output without padding. Excess pixels that do not satisfy the
              calculation will be discarded. If this mode is set, the value of `padding` must be 0.

            - ``"pad"``: Pads the input. Padding `padding` size of zero on both sides of the input.
              If this mode is set, the value of `padding` must be greater than or equal to 0.

        padding (int): The number of padding on both sides of input.
            The value should be greater than or equal to 0. Default: ``0`` .
        dilation (int): Dilation size of 1D convolution kernel. If :math:`k > 1`, the kernel is sampled
            every `k` elements. The value of `k` is in range of [1, L]. Default: ``1`` .
        group (int): Splits filter into groups, `in_channels` and `out_channels` must be
            divisible by `group`. Default: ``1`` .
        has_bias (bool): Whether the Conv1d layer has a bias parameter. Default: ``False`` .
        transposed (bool) Whether the Conv2d layer is transposed. Default: ``False``,
        eps (float): :math:`\epsilon` added to the denominator for numerical stability. Default: ``1e-5`` .
        momentum (float): A floating hyperparameter of the momentum for the
            running_mean and running_var computation. Default: ``0.9`` .
        affine (bool): A bool value. When set to ``True`` , :math:`\gamma` and :math:`\beta` can be learned.
            Default: ``True`` .
        weight_init (Union[Tensor, str, Initializer, numbers.Number]): Initialization method of weight parameter.
            It can be a Tensor, a string, an Initializer or a numbers.Number. When a string is specified,
            values from ``'TruncatedNormal'`` , ``'Normal'`` , ``'Uniform'`` , ``'HeUniform'`` and ``'XavierUniform'``
            distributions as well as constant 'One' and 'Zero' distributions are possible. Alias ``'xavier_uniform'`` ,
            ``'he_uniform'`` , ``'ones'`` and ``'zeros'`` are acceptable. Uppercase and lowercase are both acceptable.
            Refer to the values of Initializer for more details. Default: ``'normal'`` .
        bias_init (Union[Tensor, str, Initializer, numbers.Number]): Initialization method of bias parameter.
            Available initialization methods are the same as 'weight_init'. Refer to the values of
            Initializer for more details. Default: ``'zeros'`` .
        gamma_init (Union[Tensor, str, Initializer, numbers.Number]): Initializer for the :math:`\gamma` weight.
            The values of str refer to the function `initializer` including ``'zeros'`` , ``'ones'`` , etc.
            Default: ``'ones'`` .
        beta_init (Union[Tensor, str, Initializer, numbers.Number]): Initializer for the :math:`\beta` weight.
            The values of str refer to the function `initializer` including ``'zeros'`` , ``'ones'``, etc.
            Default: ``'zeros'`` .
        moving_mean_init (Union[Tensor, str, Initializer, numbers.Number]): Initializer for the moving mean.
            The values of str refer to the function `initializer` including ``'zeros'`` , ``'ones'`` , etc.
            Default: ``'zeros'`` .
        moving_var_init (Union[Tensor, str, Initializer, numbers.Number]): Initializer for the moving variance.
            The values of str refer to the function `initializer` including ``'zeros'`` , ``'ones'`` , etc.
            Default: ``'ones'`` .
        use_batch_statistics (bool): If ``true`` , use the mean value and variance value of current batch data. If
            ``false`` , use the mean value and variance value of specified value. If ``None`` , the training process
            will use the mean and variance of current batch data and track the running mean and variance, the
            evaluation process will use the running mean and variance. Default: ``None`` .

    Inputs:
        - **x** (Tensor) - Tensor of shape :math:`(N, C)` or :math:`(N, C, L)` ,
          where `N` is the batch size, `C` is the number of features or channels, and `L` is the sequence length.

    Outputs:
        Tensor of shape :math:`(N, C)` or :math:`(N, C, L)` .

        pad_mode is ``'same'``:

        .. math::
            L_{out} = \left \lceil{\frac{L_{in}}{\text{stride}}} \right \rceil

        pad_mode is ``'valid'``:

        .. math::
            L_{out} = \left \lceil{\frac{L_{in} - \text{dilation} \times (\text{kernel_size} - 1) }
            {\text{stride}}} \right \rceil

        pad_mode is ``'pad'``:

        .. math::
            L_{out} = \left \lfloor{\frac{L_{in} + 2 \times padding - (\text{kernel_size} - 1) \times
            \text{dilation} - 1 }{\text{stride}} + 1} \right \rfloor

    Raises:
        TypeError: If `in_channels`, `out_channels`, `kernel_size`, `stride`, `padding` or `dilation` is not an int.
        TypeError: If `eps` is not a float.
        ValueError: If `in_channels`, `out_channels`, `kernel_size`, `stride` or `dilation` is less than 1.
        ValueError: If `padding` is less than 0.
        ValueError: If `pad_mode` is not one of 'same', 'valid', 'pad'.
        ValueError: If `momentum` is not in range [0, 1].

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> net = nn.ConvBn1d(120, 240, 4, has_bias=False, weight_init='normal')
        >>> x = Tensor(np.ones([1, 120, 640]), mindspore.float32)
        >>> output = net(x).shape
        >>> print(output)
        (1, 240, 640)
    """
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: Union[int, Tuple[int]],
                 stride: Union[int, Tuple[int]] = 1,
                 pad_mode: str = 'valid',
                 padding: Union[int, Tuple[int, int]] = 0,
                 dilation: Union[int, Tuple[int]] = 1,
                 group: int = 1,
                 has_bias: bool = True,
                 transposed: bool = False,
                 eps: float = 1e-5,
                 momentum: float = 0.9,
                 affine: bool = True,
                 weight_init: Union[Tensor, str, Initializer, numbers.Number] = 'normal',
                 bias_init: Union[Tensor, str, Initializer, numbers.Number] = 'zeros',
                 gamma_init: Union[Tensor, str, Initializer, numbers.Number] = 'ones',
                 beta_init: Union[Tensor, str, Initializer, numbers.Number] = 'zeros',
                 moving_mean_init: Union[Tensor, str, Initializer, numbers.Number] = 'zeros',
                 moving_var_init: Union[Tensor, str, Initializer, numbers.Number] = 'ones',
                 use_batch_statistics: Optional[bool] = None) -> None:

        conv = Conv1d(
            in_channels, out_channels, kernel_size, stride, pad_mode, padding,
            dilation, group, has_bias, weight_init, bias_init
        )
        bn = _BatchNorm1d(
            out_channels, eps, momentum, affine, gamma_init, beta_init,
            moving_mean_init, moving_var_init, use_batch_statistics
        )
        super(ConvBn1d, self).__init__(
            ConvBn1d._conv1d_real, conv, bn, stride, pad_mode, padding, dilation, group, has_bias,
            weight_init, bias_init, use_batch_statistics
        )

    @staticmethod
    def _conv1d_real(inputs: Tensor,
                     weight: Tensor,
                     stride: Union[int, Tuple[int]] = 1,
                     pad_mode: str = 'valid',
                     padding: Union[int, Tuple[int]] = 0,
                     dilation: Union[int, Tuple[int]] = 1,
                     group: int = 1) -> Tensor:
        """Implementation of auxiliary 1D Convolution for ConvBn1d class"""
        x = P.expand_dims(inputs, 2)
        if isinstance(padding, tuple):
            padding_2d = (0, 0, padding[0], padding[0])
        elif isinstance(padding, int):
            padding_2d = (0, 0, padding, padding)
        else:
            raise TypeError(
                f'When expanding padding, the type must be integer or tuple[int], but got {type(padding)}'
            )

        if isinstance(stride, tuple):
            stride_2d = (1, stride[0])
        elif isinstance(stride, int):
            stride_2d = (1, stride)
        else:
            raise TypeError(
                f'When expanding stride, the type must be integer or tuple[int], but got {type(stride)}'
            )

        if isinstance(dilation, tuple):
            dilation_2d = (1, dilation[0])
        elif isinstance(dilation, int):
            dilation_2d = (1, dilation)
        else:
            raise TypeError(
                f'When expanding dilation, the type must be integer or tuple[int], but got {type(dilation)}'
            )

        out = P.conv2d(x, weight, pad_mode, padding_2d, stride_2d, dilation_2d, group)
        return P.squeeze(out, 2)
