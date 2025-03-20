# Copyright 2020-2021 Huawei Technologies Co., Ltd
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
"""conv"""
from __future__ import absolute_import

import math
import numpy as np

from mindspore import context
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer, HeUniform, Uniform, _calculate_fan_in_and_fan_out
from mindspore.common.tensor import Tensor
from mindspore import _checkparam as Validator
from mindspore._checkparam import twice, _check_3d_int_or_tuple
from mindspore._extends import cell_attr_register
from mindspore.nn.cell import Cell
from mindspore.ops.primitive import _primexpr

__all__ = ['Conv2d', 'Conv2dTranspose', 'Conv1d', 'Conv1dTranspose', 'Conv3d', 'Conv3dTranspose']


class _Conv(Cell):
    """
    Applies a N-D convolution over an input signal composed of several input planes.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride,
                 pad_mode,
                 padding,
                 dilation,
                 group,
                 has_bias,
                 weight_init,
                 bias_init,
                 data_format='NCHW',
                 transposed=False,
                 dtype=mstype.float32):
        """Initialize _Conv."""
        super(_Conv, self).__init__()
        self.in_channels = Validator.check_positive_int(in_channels, 'in_channels', self.cls_name)
        self.out_channels = Validator.check_positive_int(out_channels, 'out_channels', self.cls_name)
        self.kernel_size = kernel_size
        self.stride = stride
        self.pad_mode = pad_mode
        self.data_format = Validator.check_string(data_format, ['NCHW', 'NHWC', 'NCDHW'], 'format', self.cls_name)
        if context.get_context("device_target") != "GPU" and self.data_format == "NHWC":
            raise ValueError(f"For '{self.cls_name}', the \"NHWC\" format only support in GPU target, "
                             f"but got the 'format' is {self.data_format} and "
                             f"the platform is {context.get_context('device_target')}.")
        if isinstance(padding, int):
            Validator.check_non_negative_int(padding, 'padding', self.cls_name)
            self.padding = padding
        elif isinstance(padding, tuple):
            for pad in padding:
                Validator.check_non_negative_int(pad, 'padding item', self.cls_name)
            self.padding = padding
        else:
            raise TypeError(f"For '{self.cls_name}', the type of 'padding' must be int or tuple(int), "
                            f"but got {type(padding).__name__}.")

        self.dilation = dilation
        self.group = Validator.check_positive_int(group)
        self.has_bias = has_bias
        for kernel_size_elem in kernel_size:
            Validator.check_positive_int(kernel_size_elem, 'kernel_size item', self.cls_name)
        for stride_elem in stride:
            Validator.check_positive_int(stride_elem, 'stride item', self.cls_name)
        for dilation_elem in dilation:
            Validator.check_positive_int(dilation_elem, 'dilation item', self.cls_name)
        if in_channels % group != 0:
            raise ValueError(f"For '{self.cls_name}', the attr 'in_channels' must be divisible by attr 'group', "
                             f"but got 'in_channels': {in_channels} and 'group': {group}.")
        if out_channels % group != 0:
            raise ValueError(f"For '{self.cls_name}', the 'out_channels' must be divisible by attr 'group', "
                             f"but got 'out_channels': {out_channels} and 'group': {group}.")
        if transposed:
            shape = [in_channels, out_channels // group, *kernel_size]
        else:
            shape = [out_channels, *kernel_size, in_channels // group] if self.data_format == "NHWC" else \
                [out_channels, in_channels // group, *kernel_size]
        if weight_init is None:
            weight_init = HeUniform(math.sqrt(5))
        self.weight_init = weight_init
        self.weight = Parameter(initializer(self.weight_init, shape, dtype=dtype), name='weight')

        self.bias_init = bias_init
        if Validator.check_bool(has_bias, "has_bias", self.cls_name):
            if bias_init is None:
                fan_in, _ = _calculate_fan_in_and_fan_out(shape)
                if fan_in != 0:
                    bound = 1 / math.sqrt(fan_in)
                    bias_init = Uniform(bound)
                else:
                    bias_init = 'zeros'
                self.bias_init = bias_init
            self.bias = Parameter(initializer(self.bias_init, [out_channels], dtype=dtype), name='bias')
        else:
            self.bias = None

    def construct(self, *inputs):
        """Must be overridden by all subclasses."""
        raise NotImplementedError

    def extend_repr(self):
        s = 'input_channels={}, output_channels={}, kernel_size={}, ' \
            'stride={}, pad_mode={}, padding={}, dilation={}, ' \
            'group={}, has_bias={}, ' \
            'weight_init={}, bias_init={}, format={}'.format(
                self.in_channels,
                self.out_channels,
                self.kernel_size,
                self.stride,
                self.pad_mode,
                self.padding,
                self.dilation,
                self.group,
                self.has_bias,
                self.weight_init,
                self.bias_init,
                self.data_format)
        return s


class Conv2d(_Conv):
    r"""
    2D convolution layer.

    Applies a 2D convolution over an input tensor with size :math:`(N, C_{in}, L_{in})` and get the output with size :math:`(N, C_{out}, L_{out})`.
    The output value is calculated by

    .. math::

        \text{out}(N_i, C_{\text{out}_j}) = \text{bias}(C_{\text{out}_j}) +
        \sum_{k = 0}^{C_{in} - 1} \text{ccor}({\text{weight}(C_{\text{out}_j}, k), \text{X}(N_i, k)})

    where
    - :math:`N` is the batch size
    - :math:`C` is the number of channel
    - :math:`H` is the feature height
    - :math:`W` is the feature width
    - :math:`bias` is the bias of the output channel
    - :math:`ccor` is the `cross-correlation <https://en.wikipedia.org/wiki/Cross-correlation>`_ operator

    Refer to `Gradient Based Learning Applied to Document Recognition
    <http://vision.stanford.edu/cs598_spring07/papers/Lecun98.pdf>`_
    and `ConvNets <http://cs231n.github.io/convolutional-networks/>`_ for more details of convolution layers.


    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size  (Union[int, tuple[int]]): Size of the convolving kernel.
        stride (Union[int, tuple[int]], optional): Stride of the convolution. Default: ``1`` .
        pad_mode (str, optional): Padding mode of 0-padding to the input. ``"same"`` , ``"valid"`` or ``"pad"``. Default: ``"same"`` .
        padding (Union[int, tuple[int]], optional): Amount of padding on the height and width dimensions of the input 
            when `pad_mode` is ``"pad"``. Default: ``0`` .
        dilation (Union[int, tuple[int]], optional): Spacing between kernel elements. Default: ``1`` .
        group (int, optional): Number of groups for the convolution. Default: ``1`` .
        has_bias (bool, optional): Whether to add a learnable bias to the output.  Default: ``False`` .
        weight_init (Union[Tensor, str, Initializer, numbers.Number], optional): Initialization method of weight parameter.
            Initialization method of weight parameter.
            The optinal string values are ``'TruncatedNormal'``, ``'Normal'``, ``'Uniform'``, ``'HeUniform'``, ``'XavierUniform'``
             'One' or 'Zero'. Uppercase and lowercase are both acceptable.
            Refer to `Initializer <https://www.mindspore.cn/docs/en/master/api_python/mindspore.common.initializer.html>`_,
            for detailed options. Default: ``None``, weight is initialized by ``'HeUniform'``.
        bias_init (Union[Tensor, str, Initializer, numbers.Number], optional): Initialization method of bias parameter.
            Available methods are the same as 'weight_init'. Default: ``None``, bias is initialized by ``'Uniform'``.
        data_format (str, optional): Data format. ``'NHWC'`` or ``'NCHW'`` . Default: ``'NCHW'`` . (NHWC is only supported on GPU now.)
        dtype (:class:`mindspore.dtype`, optional): Data type of learnable parameters. Default: ``mstype.float32``.

        
    The two paramaters, `pad_mode` and `padding`, together control the 0-padding applied to the input.
    
    The `pad_mode` can be:
    
        - `"same"`: add paddings to each side of the input, so that the shape of input and output are the same when `stride` is ``1``.
              The amount of paddings is automatically calculated by the operator. 
              If the result is even, the paddings are equally added to each side.
              If it is odd, the extra padding goes to the right/bottom side.
              The `padding` parameter must be 0 in this mode.
        - ``"valid"``: no padding is applied to the input, and the output returns the maximum
              possible height and width. Extra pixels that could not complete a full stride will
              be discarded. The `padding` parameter must be 0 in this mode.
        - ``"pad"``: Add specified amount of paddings to each side of input, which is determined by `padding`. 
              `padding`>=0 in this mode.


    Inputs:
        Tensor of shape :math:`(N, C_{in}, H_{in}, W_{in})` or :math:`(N, H_{in}, W_{in}, C_{in})`.

    Outputs:
        Tensor of shape :math:`(N, C_{out}, H_{out}, W_{out})` or :math:`(N, H_{out}, W_{out}, C_{out})`, where

        - when pad_mode is ``'same'``:

            .. math::
                \begin{array}{ll} \\
                    H_{out} = \left \lceil{\frac{H_{in}}{\text{stride[0]}}} \right \rceil \\
                    W_{out} = \left \lceil{\frac{W_{in}}{\text{stride[1]}}} \right \rceil \\
                \end{array}

        - when pad_mode is ``'valid'``:

            .. math::
                \begin{array}{ll} \\
                    H_{out} = \left \lceil{\frac{H_{in} - \text{dilation[0]} \times (\text{kernel_size[0]} - 1) }
                    {\text{stride[0]}}} \right \rceil \\
                    W_{out} = \left \lceil{\frac{W_{in} - \text{dilation[1]} \times (\text{kernel_size[1]} - 1) }
                    {\text{stride[1]}}} \right \rceil \\
                \end{array}

        - when pad_mode is ``'pad'``:

            .. math::
                \begin{array}{ll} \\
                    H_{out} = \left \lfloor{\frac{H_{in} + padding[0] + padding[1] - (\text{kernel_size[0]} - 1) \times
                    \text{dilation[0]} - 1 }{\text{stride[0]}} + 1} \right \rfloor \\
                    W_{out} = \left \lfloor{\frac{W_{in} + padding[2] + padding[3] - (\text{kernel_size[1]} - 1) \times
                    \text{dilation[1]} - 1 }{\text{stride[1]}} + 1} \right \rfloor \\
                \end{array}

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Note:
        Ascend platform only supports group convolution in depthwise convolution scenarios.
        In other words, `group>1` must perform with condition `in\_channels` = `out\_channels` = `group`.

    Examples:
        >>> import mindspore
        >>> from mindspore import Tensor, nn
        >>> import numpy as np
        >>> net = nn.Conv2d(120, 240, 4, has_bias=False, weight_init='normal')
        >>> x = Tensor(np.ones([1, 120, 1024, 640]), mindspore.float32)
        >>> output = net(x).shape
        >>> print(output)
        (1, 240, 1024, 640)
    """

    @cell_attr_register
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 pad_mode='same',
                 padding=0,
                 dilation=1,
                 group=1,
                 has_bias=False,
                 weight_init=None,
                 bias_init=None,
                 data_format='NCHW',
                 dtype=mstype.float32):
        """Initialize Conv2d."""
        kernel_size = twice(kernel_size)
        stride = twice(stride)
        self._dilation = dilation
        dilation = twice(dilation)
        Validator.check_positive_int(group, 'group', self.cls_name)
        if not (in_channels % group == 0 and out_channels % group == 0):
            raise ValueError(f"The argument 'group' should be divisible by 'in_channels' " \
                             f"and 'out_channels', but got group:{group}, in_channels:{in_channels}, " \
                             f"out_channels:{out_channels}.")
        super(Conv2d, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            pad_mode,
            padding,
            dilation,
            group,
            has_bias,
            weight_init,
            bias_init,
            data_format,
            dtype=dtype)
        self.conv2d = P.Conv2D(out_channel=self.out_channels,
                               kernel_size=self.kernel_size,
                               mode=1,
                               pad_mode=self.pad_mode,
                               pad=self.padding,
                               stride=self.stride,
                               dilation=self.dilation,
                               group=self.group,
                               data_format=self.data_format)
        self.bias_add = P.BiasAdd(data_format=self.data_format)

    def construct(self, x):
        output = self.conv2d(x, self.weight)
        if self.has_bias:
            output = self.bias_add(output, self.bias)
        return output


class Conv1d(_Conv):
    r"""
    1D convolution layer.

    Applies a 1D convolution over the multi-channel input sequence with size :math:`(N, C_{in}, L_{in})` and get the output with size :math:`(N, C_{out}, L_{out})`.
    The output value is calculated by

    .. math::

        \text{out}(N_i, C_{\text{out}_j}) = \text{bias}(C_{\text{out}_j}) +
        \sum_{k = 0}^{C_{in} - 1} \text{ccor}({\text{weight}(C_{\text{out}_j}, k), \text{input}(N_i, k)})

    where
    - :math:`N` is the batch size
    - :math:`C` is the number of channel
    - :math:`L` is the sequence length
    - :math:`bias` is the bias of the output channel
    - :math:`ccor` is the `cross-correlation <https://en.wikipedia.org/wiki/Cross-correlation>`_ operator
     
    Refer to `Gradient Based Learning Applied to Document Recognition
    <http://vision.stanford.edu/cs598_spring07/papers/Lecun98.pdf>`_
    and `ConvNets <http://cs231n.github.io/convolutional-networks/>`_ for more details of convolution layers.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size (int): Size of the convolving kernel.
        stride (int, optional): Stride of the convolution. Default: ``1`` .
        pad_mode (str, optional): Padding mode of 0-padding to the input. ``"same"`` , ``"valid"`` or ``"pad"``. Default: ``"same"`` .
        padding (Union(int, tuple[int], list[int]), optional):  Amount of padding added to both side of input when `pad_mode` is ``"pad"``. Default: ``0`` .
        dilation (Union(int, tuple[int]), optional): Spacing between kernel elements. Default: ``1`` .
        group (int, optional): Number of groups for the convolution. Default: ``1`` .
        has_bias (bool, optional): Whether to add a learnable bias to the output.  Default: ``False`` .
        weight_init (Union[Tensor, str, Initializer, numbers.Number], optional):
            Initialization method of weight parameter.
            The optinal string values are ``'TruncatedNormal'``, ``'Normal'``, ``'Uniform'``, ``'HeUniform'``, ``'XavierUniform'``
             'One' or 'Zero'. Uppercase and lowercase are both acceptable.
            Refer to `Initializer <https://www.mindspore.cn/docs/en/master/api_python/mindspore.common.initializer.html>`_,
            for detailed options. Default: ``None``, weight is initialized by ``'HeUniform'``.
        bias_init (Union[Tensor, str, Initializer, numbers.Number], optional): Initialization method of bias parameter.
            Available methods are the same as 'weight_init'. Default: ``None``, bias is initialized by ``'Uniform'``.
        dtype (:class:`mindspore.dtype`, optional): Data type of learnable parameters. Default: ``mstype.float32``.

        
    The two paramaters, `pad_mode` and `padding`, together control the 0-padding applied to the input.

    The `pad_mode` can be:
    
        - `"same"`: add paddings to both sides of the input, so that the shape of input and output are the same when `stride` is ``1``.
              The amount of paddings is automatically calculated by the operator. 
              If the result is even, the paddings are equally added to each side.
              If it is odd, the extra padding goes to the right side. 
              The `padding` parameter must be 0 in this mode.
        - ``"valid"``: no padding is applied to the input, and the output returns the maximum
              possible length. Extra pixels that could not complete a full stride will
              be discarded. The `padding` parameter must be 0 in this mode.
        - ``"pad"``: Add specified amount of paddings to both side of input, which is determined by `padding`. 
              `padding`>=0 in this mode.

    Inputs:
        Tensor of shape :math:`(N, C_{in}, L_{in})` .

    Outputs:
        Tensor of shape :math:`(N, C_{out}, L_{out})`, where

        - when pad_mode is ``'same'``:

        .. math::
            L_{out} = \left \lceil{\frac{L_{in}}{\text{stride}}} \right \rceil

        - when pad_mode is ``'valid'``:

        .. math::
            L_{out} = \left \lceil{\frac{L_{in} - \text{dilation} \times (\text{kernel_size} - 1) }
            {\text{stride}}} \right \rceil

        - when pad_mode is ``'pad'``:

        .. math::
            L_{out} = \left \lfloor{\frac{L_{in} + 2 \times padding - (\text{kernel_size} - 1) \times
            \text{dilation} - 1 }{\text{stride}} + 1} \right \rfloor

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Note:
        Ascend platform only supports group convolution in depthwise convolution scenarios.
        In other words, `group>1` must perform with condition `in\_channels` = `out\_channels` = `group`.

    Examples:
        >>> import mindspore
        >>> from mindspore import nn, ops
        >>> conv = nn.Conv1d(120, 240, 4, weight_init='normal')
        >>> x = ops.randn(1, 120, 640)
        >>> output = conv(x)
        >>> print(output.shape) #(1, 240, 640)
    """

    @cell_attr_register
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 pad_mode='same',
                 padding=0,
                 dilation=1,
                 group=1,
                 has_bias=False,
                 weight_init=None,
                 bias_init=None,
                 dtype=mstype.float32):
        """Initialize Conv1d."""
        Validator.check_value_type("kernel_size", kernel_size, [int], self.cls_name)
        Validator.check_value_type("stride", stride, [int], self.cls_name)
        Validator.check_value_type("padding", padding, [int], self.cls_name)
        Validator.check_value_type("dilation", dilation, [int], self.cls_name)
        Validator.check_int(kernel_size, 1, Validator.GE, 'kernel_size', self.cls_name)
        Validator.check_int(stride, 1, Validator.GE, 'stride', self.cls_name)
        Validator.check_non_negative_int(padding, 'padding', self.cls_name)
        Validator.check_int(dilation, 1, Validator.GE, 'dilation', self.cls_name)
        Validator.check_positive_int(group, 'group', self.cls_name)
        if not (in_channels % group == 0 and out_channels % group == 0):
            raise ValueError(f"The argument 'group' should be divisible by 'in_channels' " \
                             f"and 'out_channels', but got group:{group}, in_channels:{in_channels}, " \
                             f"out_channels:{out_channels}.")
        kernel_size = (1, kernel_size)
        stride = (1, stride)
        dilation = (1, dilation)
        get_shape = P.Shape()
        get_dtype = P.DType()
        if isinstance(weight_init, Tensor):
            weight_init_shape = get_shape(weight_init)
            Validator.check_equal_int(len(weight_init_shape), 3, 'weight_init_shape', self.cls_name)
            weight_init_dtype = get_dtype(weight_init)
            weight_init_value = weight_init.asnumpy()
            weight_init_value = np.expand_dims(weight_init_value, 2)
            weight_init = Tensor(weight_init_value, weight_init_dtype)

        super(Conv1d, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            pad_mode,
            padding,
            dilation,
            group,
            has_bias,
            weight_init,
            bias_init,
            dtype=dtype)
        self.padding = (0, 0, padding, padding)
        Validator.check_string(pad_mode, ['valid', 'same', 'pad'], 'pad_mode', self.cls_name)
        self.conv2d = P.Conv2D(out_channel=self.out_channels,
                               kernel_size=self.kernel_size,
                               mode=1,
                               pad_mode=self.pad_mode,
                               pad=self.padding,
                               stride=self.stride,
                               dilation=self.dilation,
                               group=self.group)
        self.bias_add = P.BiasAdd()
        self.expand_dims = P.ExpandDims()
        self.squeeze = P.Squeeze(2)
        self.shape = P.Shape()

    def construct(self, x):
        x = self.expand_dims(x, 2)
        output = self.conv2d(x, self.weight)
        if self.has_bias:
            output = self.bias_add(output, self.bias)

        output = self.squeeze(output)
        return output


class Conv3d(_Conv):
    r"""
    3D convolution layer.

    Applies a 3D convolution over an input tensor with size :math:`(N, C_{in}, D_{in}, H_{in}, W_{in})` and 
    get the output with size :math:`(N, C_{out}, D_{out}, H_{out}, W_{out})`.
    The output value is calculated by
    
    .. math::

        \text{out}(N_i, C_{\text{out}_j}) = \text{bias}(C_{\text{out}_j}) +
        \sum_{k = 0}^{C_{in} - 1} \text{ccor}({\text{weight}(C_{\text{out}_j}, k), \text{input}(N_i, k)})

    where
    - :math:`N` is the batch size
    - :math:`C` is the number of channel
    - :math:`D` is the feature depth
    - :math:`H` is the feature height
    - :math:`W` is the feature width
    - :math:`bias` is the bias of the output channel
    - :math:`ccor` is the `cross-correlation <https://en.wikipedia.org/wiki/Cross-correlation>`_ operator

    The output is calculated based on formula:

    Refer to `Gradient Based Learning Applied to Document Recognition
    <http://vision.stanford.edu/cs598_spring07/papers/Lecun98.pdf>`_
    and `ConvNets <http://cs231n.github.io/convolutional-networks/>`_ for more details of convolution layers.


    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size  (Union[int, tuple[int]]): Size of the convolving kernel.
        stride (Union[int, tuple[int]], optional): Stride of the convolution. Default: ``1`` .
        pad_mode (str, optional): Padding mode of 0-padding to the input. ``"same"`` , ``"valid"`` or ``"pad"``. Default: ``"same"`` .
        padding (Union[int, tuple[int]], optional): Amount of padding on depth, height and width dimensions of the input 
            when `pad_mode` is ``"pad"``. Default: ``0`` .
        dilation (Union[int, tuple[int]], optional): Spacing between kernel elements. Default: ``1`` .
        group (int, optional): Number of groups for the convolution. Default: ``1`` .
        has_bias (bool, optional): Whether to add a learnable bias to the output.  Default: ``False`` .
        weight_init (Union[Tensor, str, Initializer, numbers.Number], optional): Initialization method of weight parameter.
            Initialization method of weight parameter.
            The optinal string values are ``'TruncatedNormal'``, ``'Normal'``, ``'Uniform'``, ``'HeUniform'``, ``'XavierUniform'``
             'One' or 'Zero'. Uppercase and lowercase are both acceptable.
            Refer to `Initializer <https://www.mindspore.cn/docs/en/master/api_python/mindspore.common.initializer.html>`_,
            for detailed options. Default: ``None``, weight is initialized by ``'HeUniform'``.
        bias_init (Union[Tensor, str, Initializer, numbers.Number], optional): Initialization method of bias parameter.
            Available methods are the same as 'weight_init'. Default: ``None``, bias is initialized by ``'Uniform'``.
        data_format (str, optional): Data format. Currently only support ``'NCDHW'``.
        dtype (:class:`mindspore.dtype`, optional): Data type of learnable parameters. Default: ``mstype.float32``.

    
    The two paramaters, `pad_mode` and `padding`, together control the 0-padding applied to the input.
    
    The `pad_mode` can be:
    
        - `"same"`: add paddings to each side of the input, so that the shape of input and output are the same when `stride` is ``1``.
              The amount of paddings is automatically calculated by the operator. 
              If the result is even, the paddings are equally added to each side.
              If it is odd, the extra padding goes to the front/right/bottom side.
              The `padding` parameter must be 0 in this mode.
        - ``"valid"``: no padding is applied to the input, and the output returns the maximum
              possible depth, height and width. Extra pixels that could not complete a full stride will
              be discarded. The `padding` parameter must be 0 in this mode.
        - ``"pad"``: Add specified amount of paddings to each side of input, which is determined by `padding`. 
              `padding`>=0 in this mode.


    Inputs:
        Tensor of shape :math:`(N, C_{in}, D_{in}, H_{in}, W_{in})`.

    Outputs:
        Tensor of shape is :math:`(N, C_{out}, D_{out}, H_{out}, W_{out})`, where 

        - when pad_mode is ``'same'`` :

            .. math::
                \begin{array}{ll} \\
                    D_{out} = \left \lceil{\frac{D_{in}}{\text{stride[0]}}} \right \rceil \\
                    H_{out} = \left \lceil{\frac{H_{in}}{\text{stride[1]}}} \right \rceil \\
                    W_{out} = \left \lceil{\frac{W_{in}}{\text{stride[2]}}} \right \rceil \\
                \end{array}


        - when pad_mode is ``'valid'`` :

            .. math::
                \begin{array}{ll} \\
                    D_{out} = \left \lfloor{\frac{D_{in} - \text{dilation[0]} \times (\text{kernel_size[0]} - 1) }
                    {\text{stride[0]}} + 1} \right \rfloor \\
                    H_{out} = \left \lfloor{\frac{H_{in} - \text{dilation[1]} \times (\text{kernel_size[1]} - 1) }
                    {\text{stride[1]}} + 1} \right \rfloor \\
                    W_{out} = \left \lfloor{\frac{W_{in} - \text{dilation[2]} \times (\text{kernel_size[2]} - 1) }
                    {\text{stride[2]}} + 1} \right \rfloor \\
                \end{array}

        - when pad_mode is ``'pad'`` :

            .. math::
                \begin{array}{ll} \\
                    D_{out} = \left \lfloor{\frac{D_{in} + padding[0] + padding[1] - (\text{dilation[0]} - 1) \times
                    \text{kernel_size[0]} - 1 }{\text{stride[0]}} + 1} \right \rfloor \\
                    H_{out} = \left \lfloor{\frac{H_{in} + padding[2] + padding[3] - (\text{dilation[1]} - 1) \times
                    \text{kernel_size[1]} - 1 }{\text{stride[1]}} + 1} \right \rfloor \\
                    W_{out} = \left \lfloor{\frac{W_{in} + padding[4] + padding[5] - (\text{dilation[2]} - 1) \times
                    \text{kernel_size[2]} - 1 }{\text{stride[2]}} + 1} \right \rfloor \\
                \end{array}

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

        
    Note:
        Ascend platform only supports input of float16. CPU and GPU support input of float16 and float32.
        
    Note:
        Ascend platform only supports group convolution in depthwise convolution scenarios.
        In other words, `group>1` must perform with condition `in\_channels` = `out\_channels` = `group`.

    Examples:
        >>> import mindspore
        >>> from mindspore import nn, ops
        >>> x = ops.randn(16, 3, 10, 32, 32)
        >>> conv3d = nn.Conv3d(in_channels=3, out_channels=32, kernel_size=(4, 3, 3))
        >>> output = conv3d(x)
        >>> print(output.shape) # (16, 32, 10, 32, 32)
    """

    @cell_attr_register
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 pad_mode='same',
                 padding=0,
                 dilation=1,
                 group=1,
                 has_bias=False,
                 weight_init=None,
                 bias_init=None,
                 data_format='NCDHW',
                 dtype=mstype.float32):
        """Initialize Conv3d."""
        if not (in_channels % group == 0 and out_channels % group == 0):
            raise ValueError("The argument 'group' should be divisible by 'in_channels' " \
                             "and 'out_channels'")

        kernel_size = _check_3d_int_or_tuple("kernel_size", kernel_size, self.cls_name)
        stride = _check_3d_int_or_tuple("stride", stride, self.cls_name)
        dilation = _check_3d_int_or_tuple("dilation", dilation, self.cls_name)
        Validator.check_value_type('padding', padding, (int, tuple), self.cls_name)
        if isinstance(padding, tuple):
            Validator.check_equal_int(len(padding), 6, 'padding size', self.cls_name)
        super(Conv3d, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            pad_mode,
            padding,
            dilation,
            group,
            has_bias,
            weight_init,
            bias_init,
            data_format,
            dtype=dtype)
        out_channels = self.out_channels // group
        self.conv3d = P.Conv3D(out_channel=out_channels,
                               kernel_size=self.kernel_size,
                               mode=1,
                               pad_mode=self.pad_mode,
                               pad=self.padding,
                               stride=self.stride,
                               dilation=self.dilation,
                               group=1,
                               data_format=self.data_format)
        self.bias_add = P.BiasAdd(data_format=self.data_format)
        self.shape = P.Shape()
        self.concat = P.Concat(1)
        self.split_0 = P.Split(0, self.group)
        self.split_1 = P.Split(1, self.group)

    def construct(self, x):
        if self.group == 1:
            out = self.conv3d(x, self.weight)
            if self.has_bias:
                out = self.bias_add(out, self.bias)
        else:
            features = self.split_1(x)
            weights = self.split_0(self.weight)
            outputs = ()
            for i in range(self.group):
                output = self.conv3d(features[i], weights[i])
                outputs = outputs + (output,)
            out = self.concat(outputs)
            if self.bias is not None:
                new_shape = [1 for _ in range(out.ndim)]
                new_shape[1] = self.out_channels
                out = out + self.bias.reshape(new_shape)
        return out


class Conv3dTranspose(_Conv):
    r"""
    3D transposed convolution layer.

    This layer can be seen as the gradient of Conv3d with respect to its input. 
    The shape of input and output is expected to be ``NCDHW``, where
    - :math:`N` is the batch size
    - :math:`C` is the number of channel
    - :math:`D` is the feature depth
    - :math:`H` is the feature height
    - :math:`W` is the feature width
    

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size  (Union[int, tuple[int]]): Size of the convolving kernel.
        stride (Union[int, tuple[int]], optional): Stride of the convolution. Default: ``1`` .
        pad_mode (str, optional): Padding mode of 0-padding to the input. ``"same"`` , ``"valid"`` or ``"pad"``. Default: ``"same"`` .
        padding (Union[int, tuple[int]], optional): Amount of padding on the depth, height and width dimensions of the input 
            when `pad_mode` is ``"pad"``. Default: ``0`` .
        dilation (Union[int, tuple[int]], optional): Spacing between kernel elements. Default: ``1`` .
        group (int, optional): Number of groups for the convolution. Default: ``1`` .
        output_padding (Union[int, tuple[int]], optional): Amount of padding on the depth, height and width directions of the output. Default: ``0`` .
        has_bias (bool, optional): Whether to add a learnable bias to the output.  Default: ``False`` .
        weight_init (Union[Tensor, str, Initializer, numbers.Number], optional): Initialization method of weight parameter.
            Initialization method of weight parameter.
            The optinal string values are ``'TruncatedNormal'``, ``'Normal'``, ``'Uniform'``, ``'HeUniform'``, ``'XavierUniform'``
             'One' or 'Zero'. Uppercase and lowercase are both acceptable.
            Refer to `Initializer <https://www.mindspore.cn/docs/en/master/api_python/mindspore.common.initializer.html>`_,
            for detailed options. Default: ``None``, weight is initialized by ``'HeUniform'``.
        bias_init (Union[Tensor, str, Initializer, numbers.Number], optional): Initialization method of bias parameter.
            Available methods are the same as 'weight_init'. Default: ``None``, bias is initialized by ``'Uniform'``.
        data_format (str, optional): Data format. Currently only support ``'NCDHW'``.
        dtype (:class:`mindspore.dtype`, optional): Data type of learnable parameters. Default: ``mstype.float32``.

    The two paramaters, `pad_mode` and `padding`, together control the 0-padding applied to the input.
    
    The `pad_mode` can be:
    
            - `"same"`: add paddings to each side of the input, so that the shape of input and output are the same when `stride` is ``1``.
              The amount of paddings is automatically calculated by the operator. 
              If the result is even, the paddings are equally added to each side.
              If it is odd, the extra padding goes to the front/right/bottom side.
              The `padding` parameter must be 0 in this mode.
        - ``"valid"``: no padding is applied to the input, and the output returns the maximum
              possible depth, height and width. Extra pixels that could not complete a full stride will
              be discarded. The `padding` parameter must be 0 in this mode.
        - ``"pad"``: Add specified amount of paddings to each side of input, which is determined by `padding`. 
              `padding`>=0 in this mode.

        
    Inputs:
        Tensor of shape :math:`(N, C_{in}, D_{in}, H_{in}, W_{in})`.
        
    Outputs:
        Tensor, the shape is :math:`(N, C_{out}, D_{out}, H_{out}, W_{out})`.

        - when pad_mode is ``'same'`` :

            .. math::
                \begin{array}{ll} \\
                    D_{out} = \left \lfloor{\frac{D_{in}}{\text{stride[0]}} + 1} \right \rfloor \\
                    H_{out} = \left \lfloor{\frac{H_{in}}{\text{stride[1]}} + 1} \right \rfloor \\
                    W_{out} = \left \lfloor{\frac{W_{in}}{\text{stride[2]}} + 1} \right \rfloor \\
                \end{array}


        - when pad_mode is ``'valid'`` :

            .. math::
                \begin{array}{ll} \\
                    D_{out} = \left \lfloor{\frac{D_{in} - \text{dilation[0]} \times (\text{kernel_size[0]} - 1) }
                    {\text{stride[0]}} + 1} \right \rfloor \\
                    H_{out} = \left \lfloor{\frac{H_{in} - \text{dilation[1]} \times (\text{kernel_size[1]} - 1) }
                    {\text{stride[1]}} + 1} \right \rfloor \\
                    W_{out} = \left \lfloor{\frac{W_{in} - \text{dilation[2]} \times (\text{kernel_size[2]} - 1) }
                    {\text{stride[2]}} + 1} \right \rfloor \\
                \end{array}

        - when pad_mode is ``'pad'`` :

            .. math::
                \begin{array}{ll} \\
                    D_{out} = \left \lfloor{\frac{D_{in} + padding[0] + padding[1] - (\text{dilation[0]} - 1) \times
                    \text{kernel_size[0]} - 1 }{\text{stride[0]}} + 1} \right \rfloor \\
                    H_{out} = \left \lfloor{\frac{H_{in} + padding[2] + padding[3] - (\text{dilation[1]} - 1) \times
                    \text{kernel_size[1]} - 1 }{\text{stride[1]}} + 1} \right \rfloor \\
                    W_{out} = \left \lfloor{\frac{W_{in} + padding[4] + padding[5] - (\text{dilation[2]} - 1) \times
                    \text{kernel_size[2]} - 1 }{\text{stride[2]}} + 1} \right \rfloor \\
                \end{array}
            

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``
        
    Note:
        Supports input of float16 and float32 currently.
        
    Note:
        Atlas A2 training series products do not support `output_padding` currently.

    Note:
        Ascend platform does not support group convolution, i.e. `group>1`。
        
    Examples:
        >>> import mindspore
        >>> from mindspore import ops, nn
        >>> x = ops.randn(32, 16, 10, 32, 32)
        >>> conv3d_transpose = nn.Conv3dTranspose(in_channels=16, out_channels=3, kernel_size=(4, 6, 2),
        ...                                       pad_mode='pad')
        >>> output = conv3d_transpose(x)
        >>> print(output.shape) # (32, 3, 13, 37, 33)
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 pad_mode="same",
                 padding=0,
                 dilation=1,
                 group=1,
                 output_padding=0,
                 has_bias=False,
                 weight_init=None,
                 bias_init=None,
                 data_format='NCDHW',
                 dtype=mstype.float32):
        """Initialize Conv3dTranspose."""
        if not (in_channels % group == 0 and out_channels % group == 0):
            raise ValueError("The argument 'group' should be divisible by 'in_channels' " \
                             "and 'out_channels'")

        kernel_size = _check_3d_int_or_tuple("kernel_size", kernel_size, self.cls_name)
        stride = _check_3d_int_or_tuple("stride", stride, self.cls_name)
        dilation = _check_3d_int_or_tuple("dilation", dilation, self.cls_name)
        Validator.check_value_type('padding', padding, (int, tuple), self.cls_name)
        if isinstance(padding, tuple):
            Validator.check_equal_int(len(padding), 6, 'padding size', self.cls_name)
        self.output_padding = _check_3d_int_or_tuple("output_padding", output_padding, self.cls_name,
                                                     greater_zero=False)
        super(Conv3dTranspose, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            pad_mode,
            padding,
            dilation,
            group,
            has_bias,
            weight_init,
            bias_init,
            data_format,
            transposed=True,
            dtype=dtype)
        self.conv3d_transpose = P.Conv3DTranspose(in_channel=self.in_channels,
                                                  out_channel=self.out_channels,
                                                  kernel_size=self.kernel_size,
                                                  mode=1,
                                                  pad_mode=self.pad_mode,
                                                  pad=self.padding,
                                                  stride=self.stride,
                                                  dilation=self.dilation,
                                                  group=self.group,
                                                  output_padding=self.output_padding,
                                                  data_format=self.data_format)
        self.bias_add = P.BiasAdd(data_format=self.data_format)
        self.shape = P.Shape()

    def construct(self, x):
        output = self.conv3d_transpose(x, self.weight)
        if self.has_bias:
            output = self.bias_add(output, self.bias)
        return output


def _deconv_output_length(is_valid, is_same, is_pad, input_length, filter_size, stride_size, dilation_size, padding):
    """Calculate the width and height of output."""
    length = 0
    filter_size = filter_size + (filter_size - 1) * (dilation_size - 1)
    if is_valid:
        if filter_size - stride_size > 0:
            length = input_length * stride_size + filter_size - stride_size
        else:
            length = input_length * stride_size
    elif is_same:
        length = input_length * stride_size
    elif is_pad:
        length = input_length * stride_size - padding + filter_size - stride_size

    return length


class Conv2dTranspose(_Conv):
    r"""
    2D transposed convolution layer.

    This layer can be seen as the gradient of Conv2d with respect to its input. 
    The shape of input and output is expected to be ``NCHW``, where
    - :math:`N` is the batch size
    - :math:`C` is the number of channel
    - :math:`H` is the feature height
    - :math:`W` is the feature width

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size  (Union[int, tuple[int]]): Size of the convolving kernel.
        stride (Union[int, tuple[int]], optional): Stride of the convolution. Default: ``1`` .
        pad_mode (str, optional): Padding mode of 0-padding to the input. ``"same"`` , ``"valid"`` or ``"pad"``. Default: ``"same"`` .
        padding (Union[int, tuple[int]], optional): Amount of padding on the height and width dimensions of the input 
            when `pad_mode` is ``"pad"``. Default: ``0`` .
        output_padding (Union[int, tuple[int]]): Amount of padding on the height and width directions of the output. Default: ``0`` .
        dilation (Union[int, tuple[int]], optional): Spacing between kernel elements. Default: ``1`` .
        group (int, optional): Number of groups for the convolution. Default: ``1`` .
        has_bias (bool, optional): Whether to add a learnable bias to the output.  Default: ``False`` .
        weight_init (Union[Tensor, str, Initializer, numbers.Number], optional): Initialization method of weight parameter.
            Initialization method of weight parameter.
            The optinal string values are ``'TruncatedNormal'``, ``'Normal'``, ``'Uniform'``, ``'HeUniform'``, ``'XavierUniform'``
             'One' or 'Zero'. Uppercase and lowercase are both acceptable.
            Refer to `Initializer <https://www.mindspore.cn/docs/en/master/api_python/mindspore.common.initializer.html>`_,
            for detailed options. Default: ``None``, weight is initialized by ``'HeUniform'``.
        bias_init (Union[Tensor, str, Initializer, numbers.Number], optional): Initialization method of bias parameter.
            Available methods are the same as 'weight_init'. Default: ``None``, bias is initialized by ``'Uniform'``.
        dtype (:class:`mindspore.dtype`, optional): Data type of learnable parameters. Default: ``mstype.float32``.

    The two paramaters, `pad_mode` and `padding`, together control the 0-padding applied to the input.
    
    The `pad_mode` can be:
    
        - `"same"`: add paddings to each side of the input, so that the shape of input and output are the same when `stride` is ``1``.
              The amount of paddings is automatically calculated by the operator. 
              If the result is even, the paddings are equally added to each side.
              If it is odd, the extra padding goes to the right/bottom side.
              The `padding` parameter must be 0 in this mode.
        - ``"valid"``: no padding is applied to the input, and the output returns the maximum
              possible height and width. Extra pixels that could not complete a full stride will
              be discarded. The `padding` parameter must be 0 in this mode.
        - ``"pad"``: Add specified amount of paddings to each side of input, which is determined by `padding`. 
              `padding`>=0 in this mode.


    Inputs:
        Tensor of shape :math:`(N, C_{in}, H_{in}, W_{in})`.

    Outputs:
        Tensor of shape :math:`(N, C_{out}, H_{out}, W_{out})`, where

        - when pad_mode is ``'same'``:

            .. math::
                \begin{array}{ll} \\
                    H_{out} = \text H_{in}\times \text {stride[0]} \\
                    W_{out} = \text W_{in}\times \text {stride[1]} \\
                \end{array}

        - when pad_mode is ``'valid'``:

            .. math::
                \begin{array}{ll} \\
                    H_{out} = \text H_{in}\times \text {stride[0]} + \max\{(\text{dilation[0]} - 1) \times
                    (\text{kernel_size[0]} - 1) - \text {stride[0]}, 0 \} \\
                    W_{out} = \text W_{in}\times \text {stride[1]} + \max\{(\text{dilation[1]} - 1) \times
                    (\text{kernel_size[1]} - 1) - \text {stride[1]}, 0 \} \\
                \end{array}

        - when pad_mode is ``'pad'``:

            .. math::
                \begin{array}{ll} \\
                    H_{out} = \text H_{in}\times \text {stride[0]} - (padding[0] + padding[1])
                    + \text{kernel_size[0]} + (\text{dilation[0]} - 1) \times
                    (\text{kernel_size[0]} - 1) - \text {stride[0]} + \text {output_padding[0]} \\
                    W_{out} = \text W_{in}\times \text {stride[1]} - (padding[2] + padding[3])
                    + \text{kernel_size[1]} + (\text{dilation[1]} - 1) \times
                    (\text{kernel_size[1]} - 1) - \text {stride[1]} + \text {output_padding[1]} \\
                \end{array}


    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> from mindspore import nn, ops
        >>> net = nn.Conv2dTranspose(3, 64, 4, has_bias=False, weight_init='normal', pad_mode='pad')
        >>> x = ops.randn(1, 3, 16, 50)
        >>> output = net(x)
        >>> print(output.shape) # (1, 64, 19, 53)
        """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 pad_mode='same',
                 padding=0,
                 output_padding=0,
                 dilation=1,
                 group=1,
                 has_bias=False,
                 weight_init=None,
                 bias_init=None,
                 dtype=mstype.float32):
        """Initialize Conv2dTranspose."""
        kernel_size = twice(kernel_size)
        stride = twice(stride)
        dilation = twice(dilation)
        Validator.check_value_type('padding', padding, (int, tuple), self.cls_name)
        if isinstance(padding, tuple):
            Validator.check_equal_int(len(padding), 4, 'padding size', self.cls_name)
        Validator.check_value_type('output_padding', output_padding, (int, tuple), self.cls_name)
        if isinstance(output_padding, tuple):
            Validator.check_equal_int(len(output_padding), 2, 'output_padding size', self.cls_name)
        # out_channels and in_channels swap.
        # cause Conv2DBackpropInput's out_channel refers to Conv2D's out_channel,
        # then Conv2dTranspose's out_channel refers to Conv2DBackpropInput's in_channel.
        super(Conv2dTranspose, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            pad_mode,
            padding,
            dilation,
            group,
            has_bias,
            weight_init,
            bias_init,
            transposed=True,
            dtype=dtype)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.shape = P.Shape()
        Validator.check_string(pad_mode, ['valid', 'same', 'pad'], 'pad_mode', self.cls_name)
        self.is_valid = self.pad_mode == 'valid'
        self.is_same = self.pad_mode == 'same'
        self.is_pad = self.pad_mode == 'pad'
        self.output_padding = output_padding

        # cause Conv2DTranspose's out_channel refers to Conv2D's out_channel.
        self.conv2d_transpose = P.Conv2DTranspose(out_channel=in_channels,
                                                  kernel_size=kernel_size,
                                                  mode=1,
                                                  pad_mode=pad_mode,
                                                  pad=padding,
                                                  stride=stride,
                                                  dilation=dilation,
                                                  group=group)
        self.bias_add = P.BiasAdd()
        if isinstance(self.padding, int):
            self.padding_top, self.padding_bottom, self.padding_left, self.padding_right = (self.padding,) * 4
        else:
            self.padding_top, self.padding_bottom, self.padding_left, self.padding_right = self.padding

    def shard(self, strategy):
        self.conv2d_transpose.shard(strategy)
        return self

    def construct(self, x):
        n, _, h, w = self.shape(x)
        h_out = _deconv_output_length(self.is_valid, self.is_same, self.is_pad, h, self.kernel_size[0],
                                      self.stride[0], self.dilation[0], self.padding_top + self.padding_bottom)
        w_out = _deconv_output_length(self.is_valid, self.is_same, self.is_pad, w, self.kernel_size[1],
                                      self.stride[1], self.dilation[1], self.padding_left + self.padding_right)
        conv2d_trans_ret = self.conv2d_transpose(x, self.weight, (n, self.out_channels, h_out, w_out))
        if self.has_bias:
            conv2d_trans_ret = self.bias_add(conv2d_trans_ret, self.bias)
        if isinstance(self.output_padding, tuple):
            if self.output_padding[0] < 0 or self.output_padding[0] >= max(self.dilation[0], self.stride[0]):
                raise ValueError("output_padding[0] must be in range of [0, max(stride_h, dilation_h)).")
            if self.output_padding[1] < 0 or self.output_padding[1] >= max(self.dilation[1], self.stride[1]):
                raise ValueError("output_padding[1] must be in range of [0, max(stride_w, dilation_w)).")
            if not self.is_pad and (self.output_padding[0] > 0 or self.output_padding[1] > 0):
                raise ValueError("when output_padding is not zero, pad_mode must be 'pad'")

            pad = P.Pad(paddings=((0, 0), (0, 0), (0, self.output_padding[0]), (0, self.output_padding[1])))
            return pad(conv2d_trans_ret)

        if self.output_padding == 0:
            return conv2d_trans_ret

        if self.output_padding < 0 or self.output_padding >= max(self.dilation[0], self.stride[0]):
            raise ValueError("output_padding must be in range of [0, max(stride_h, dilation_h)).")
        if self.output_padding < 0 or self.output_padding >= max(self.dilation[1], self.stride[1]):
            raise ValueError("output_padding must be in range of [0, max(stride_w, dilation_w)).")
        if not self.is_pad and self.output_padding > 0:
            raise ValueError("when output_padding is not zero, pad_mode must be 'pad'")
        pad = P.Pad(paddings=((0, 0), (0, 0), (0, self.output_padding), (0, self.output_padding)))
        return pad(conv2d_trans_ret)


@_primexpr
def _check_input_3d(input_shape, op_name):
    if len(input_shape) != 3:
        raise ValueError(f"For '{op_name}', the dimension of input must be 3d, but got {len(input_shape)}.")


class Conv1dTranspose(_Conv):
    r"""
    1D transposed convolution layer.
     
    This layer can be seen as the gradient of Conv1d with respect to its input. 
    The shape of input and output is expected to be ``NCL``, where
    - :math:`N` is the batch size
    - :math:`C` is the number of channel
    - :math:`L` is the sequence length

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size (int): Size of the convolving kernel.
        stride (int, optional): Stride of the convolution. Default: ``1`` .
        pad_mode (str, optional): Padding mode of 0-padding to the input. ``"same"`` , ``"valid"`` or ``"pad"``. Default: ``"same"`` .
        padding (Union(int, tuple[int], list[int]), optional): Amount of padding added to both side of input
            when `pad_mode` is ``"pad"``. Default: ``0`` .
        dilation (Union(int, tuple[int]), optional): Spacing between kernel elements. Default: ``1`` .
        group (int, optional): Number of groups for the convolution. Default: ``1`` .
        has_bias (bool, optional): Whether to add a learnable bias to the output.  Default: ``False`` .
        weight_init (Union[Tensor, str, Initializer, numbers.Number], optional): Initialization method of weight parameter.
            Initialization method of weight parameter.
            The optinal string values are ``'TruncatedNormal'``, ``'Normal'``, ``'Uniform'``, ``'HeUniform'``, ``'XavierUniform'``
             'One' or 'Zero'. Uppercase and lowercase are both acceptable.
            Refer to `Initializer <https://www.mindspore.cn/docs/en/master/api_python/mindspore.common.initializer.html>`_,
            for detailed options. Default: ``None``, weight is initialized by ``'HeUniform'``.
        bias_init (Union[Tensor, str, Initializer, numbers.Number], optional): Initialization method of bias parameter.
            Available methods are the same as 'weight_init'. Default: ``None``, bias is initialized by ``'Uniform'``.
        dtype (:class:`mindspore.dtype`, optional): Data type of learnable parameters. Default: ``mstype.float32``.

    The two paramaters, `pad_mode` and `padding`, together control the 0-padding applied to the input.
    
    The `pad_mode` can be:
    
        - `"same"`: add paddings to both sides of the input, so that the shape of input and output are the same when `stride` is ``1``.
              The amount of paddings is automatically calculated by the operator. 
              If the result is even, the paddings are equally added to each side.
              If it is odd, the extra padding goes to the right side. 
              The `padding` parameter must be 0 in this mode.
        - ``"valid"``: no padding is applied to the input, and the output returns the maximum
              possible length. Extra pixels that could not complete a full stride will
              be discarded. The `padding` parameter must be 0 in this mode.
        - ``"pad"``: Add specified amount of paddings to both sides of input, which is determined by `padding`. 
              `padding`>=0 in this mode.


    Inputs:
        Tensor of shape :math:`(N, C_{in}, L_{in})` .

    Outputs:
        Tensor of shape :math:`(N, C_{out}, L_{out})`, where

        - pad_mode is ``'same'``:
            :math:`L_{out} = \frac{ L_{in} + \text{stride} - 1 }{ \text{stride} }`

        - pad_mode is ``'valid'``:
            :math:`L_{out} = (L_{in} - 1) \times \text{stride} + \text{dilation} \times (\text{kernel_size} - 1) + 1`

        - pad_mode is ``'pad'``:
            :math:`L_{out} = (L_{in} - 1) \times \text{stride} - 2 \times \text{padding}
            + \text{dilation} \times (\text{kernel_size} - 1) + 1`

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> from mindspore import ops, nn
        >>> net = nn.Conv1dTranspose(3, 64, 4)
        >>> x = ops.randn(1, 3, 50)
        >>> output = net(x).shape
        >>> print(output.shape) #(1, 64, 53)
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 pad_mode='same',
                 padding=0,
                 dilation=1,
                 group=1,
                 has_bias=False,
                 weight_init=None,
                 bias_init=None,
                 dtype=mstype.float32):
        """Initialize Conv1dTranspose."""
        Validator.check_value_type("kernel_size", kernel_size, [int], self.cls_name)
        Validator.check_value_type("stride", stride, [int], self.cls_name)
        Validator.check_value_type("padding", padding, [int], self.cls_name)
        Validator.check_value_type("dilation", dilation, [int], self.cls_name)
        Validator.check_int(kernel_size, 1, Validator.GE, 'kernel_size', self.cls_name)
        Validator.check_int(stride, 1, Validator.GE, 'stride', self.cls_name)
        Validator.check_non_negative_int(padding, 'padding', self.cls_name)
        Validator.check_int(dilation, 1, Validator.GE, 'dilation', self.cls_name)
        kernel_size = (1, kernel_size)
        stride = (1, stride)
        dilation = (1, dilation)
        get_shape = P.Shape()
        get_dtype = P.DType()
        if isinstance(weight_init, Tensor):
            weight_init_shape = get_shape(weight_init)
            Validator.check_equal_int(len(weight_init_shape), 3, 'weight_init_shape', self.cls_name)
            weight_init_dtype = get_dtype(weight_init)
            weight_init_value = weight_init.asnumpy()
            weight_init_value = np.expand_dims(weight_init_value, 2)
            weight_init = Tensor(weight_init_value, weight_init_dtype)
        # out_channels and in_channels swap.
        # cause Conv2DBackpropInput's out_channel refers to Conv2D's out_channel,
        # then Conv1dTranspose's out_channel refers to Conv2DBackpropInput's in_channel.
        super(Conv1dTranspose, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            pad_mode,
            padding,
            dilation,
            group,
            has_bias,
            weight_init,
            bias_init,
            transposed=True,
            dtype=dtype)
        self.padding = (0, 0, padding, padding)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.shape = P.Shape()
        Validator.check_string(pad_mode, ['valid', 'same', 'pad'], 'pad_mode', self.cls_name)
        self.is_valid = self.pad_mode == 'valid'
        self.is_same = self.pad_mode == 'same'
        self.is_pad = self.pad_mode == 'pad'

        # cause Conv2DBackpropInput's out_channel refers to Conv2D's out_channel.
        self.conv2d_transpose = P.Conv2DBackpropInput(out_channel=in_channels,
                                                      kernel_size=kernel_size,
                                                      mode=1,
                                                      pad_mode=pad_mode,
                                                      pad=self.padding,
                                                      stride=stride,
                                                      dilation=dilation,
                                                      group=group)
        self.bias_add = P.BiasAdd()
        self.expand_dims = P.ExpandDims()
        self.squeeze = P.Squeeze(2)

    def shard(self, strategy):
        self.conv2d_transpose.shard(strategy)
        return self

    def construct(self, x):
        x_shape = self.shape(x)
        _check_input_3d(x_shape, self.cls_name)
        x = self.expand_dims(x, 2)
        n, _, h, w = self.shape(x)
        h_out = _deconv_output_length(self.is_valid, self.is_same, self.is_pad, h, self.kernel_size[0],
                                      self.stride[0], self.dilation[0], self.padding[0] + self.padding[1])
        w_out = _deconv_output_length(self.is_valid, self.is_same, self.is_pad, w, self.kernel_size[1],
                                      self.stride[1], self.dilation[1], self.padding[2] + self.padding[3])
        output = self.conv2d_transpose(x, self.weight, (n, self.out_channels, h_out, w_out))
        if self.has_bias:
            output = self.bias_add(output, self.bias)

        output = self.squeeze(output)
        return output
