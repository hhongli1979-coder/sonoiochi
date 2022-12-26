# Copyright 2020-2022 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0(the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http:  // www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""Operators for quantization."""
from __future__ import absolute_import

from mindspore.ops.primitive import Primitive, prim_attr_register
from mindspore.common.dtype import QuantDtype

__all__ = ["FakeQuantParam",]


class FakeQuantParam(Primitive):
    r"""
    Define the operation for storing quant parameter. This operation passes through input tensor to output tensor
        without any calculation.

    Args:
        quant_dtype (QuantDtype) - The valid data type of the input tensor.
        quant_algo_name (str) - Define the name of quant algorithm. Use
            `FakeQuantParam.attr_value_linear_quant_algo_name` for linear quantization specially.
        is_per_channel (bool) - Define whether quant parameter is per-channel or per-layer.
        kwargs (dict): Other quant parameter in key-value form. Please use classmethod `linear_quant_param` to create a
            linear quantization specially because key of scale and zero-point is pre-defined by MindSpore.

    Inputs:
        - *input_x* (Tensor) : Input tensor.

    Outputs:
        - Tensor: Output tensor same with `input_x`.

    Examples:
        >>> input_tensor = mindspore.Tensor(numpy.random.rand(1, 16, 5, 5), mindspore.dtype.float32)
        >>> fake_quant_param_op = FakeQuantParam.linear_quant_param(mindspore.common.dtype.QuantDtype.INT8,
        >>>                                                         0.5, 1)
        >>> output_tensor = fake_quant_param_op(input_tensor)
    """

    attr_key_linear_quant_scale = "linear_quant_scale"
    attr_key_linear_quant_zero_point = "linear_quant_zero_point"

    attr_value_linear_quant_algo_name = "linear_quant_algo"

    @prim_attr_register
    def __init__(self, quant_dtype: QuantDtype, quant_algo_name: str, is_per_channel: bool, **kwargs):
        self.add_prim_attr("quant_algo_name", quant_algo_name)
        self.add_prim_attr("is_per_channel", is_per_channel)
        self.add_prim_attr("quant_dtype", quant_dtype.value())
        for key, value in kwargs.items():
            self.add_prim_attr(key, value)

    @classmethod
    def linear_quant_param(cls, quant_dtype, scale, zp, is_per_channel=False, **kwargs):
        """
        Create a linear quantization operator based on scale and zero-point parameter.
        """
        validator.check_value_type("scale", scale, [float, tuple, list], "FakeQuantParam")
        if isinstance(scale, float):
            scale_list = [scale]
        else:
            scale_list = scale
        validator.check_value_type("zero_point", zp, [int, tuple, list], "FakeQuantParam")
        if isinstance(zp, int):
            zp_list = [zp]
        else:
            zp_list = zp
        validator.check_value_type("is_per_channel", is_per_channel, [bool], "FakeQuantParam")
        kwargs[FakeQuantParam.attr_key_linear_quant_scale] = scale_list
        kwargs[FakeQuantParam.attr_key_linear_quant_zero_point] = zp_list
        return cls(quant_dtype, FakeQuantParam.attr_value_linear_quant_algo_name, is_per_channel, **kwargs)
