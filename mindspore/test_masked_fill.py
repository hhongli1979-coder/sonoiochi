# !/usr/bin/env python3
# -*- coding: UTF-8 -*-
import numpy as np
import mindspore as ms
import mindspore.ops as ops
from mindspore.nn import Cell
from mindspore.ops import DataType, CustomRegOp, custom_info_register
from mindspore.profiler import Profiler

import te.lang.cce as tbe
from te import tvm
import te.platform as tbe_platform
from te.utils import para_check
from impl.util.platform_adapter import shape_util

ms.set_context(device_target="Ascend")
# 算子实现，注册算子信息


def masked_fill_compute_0(x, mask, value, y, kernel_name="masked_fill"):
    """
    calculating masked_fill
    :param x: TVM tensor
                   the output of previous layer
    :param mask: TVM tensor
                    mask dtype is bool
    :param value: scalar or TVM tensor
                    the value to fill in with
    :param kernel_name: str
                    kernel name, default value is "masked_fill"
    :return:y
            TVM tensor
    """

    ori_dtype = x.dtype
    if x.dtype == 'int8':
        x = tbe.cast_to(x, 'float16')

    x_shape = tbe.util.shape_to_list(x.shape)
    mask_shape = tbe.util.shape_to_list(mask.shape)
    # computer output shape
    x_shape, mask_shape, target_shape = shape_util.broadcast_shapes(x_shape, mask_shape)
    target_dtype = x.dtype

    if x_shape != target_shape:
        x = tbe.broadcast(x, target_shape)

    if x.dtype == 'int32':
        mask = tbe.cast_to(mask, 'float16')
    mask = tbe.cast_to(mask, x.dtype)
    if mask_shape != target_shape:
        mask = tbe.broadcast(mask, target_shape)

    if value.dtype != x.dtype:
        value = tbe.cast_to(value, x.dtype)
    value = tbe.broadcast(value, target_shape)

    tensor_ones = tbe.broadcast(tvm.const(1, target_dtype), target_shape)

    y = tbe.vcmpsel(mask, tensor_ones, 'ne', x, value)

    if y.dtype != ori_dtype:
        y = tbe.cast_to(y, ori_dtype)

    return y


def masked_fill_compute_1(x, mask, value, y, kernel_name="masked_fill"):
    """
    calculating masked_fill
    :param x: TVM tensor
                   the output of previous layer
    :param mask: TVM tensor
                    mask dtype is bool
    :param value: scalar or TVM tensor
                    the value to fill in with
    :param kernel_name: str
                    kernel name, default value is "masked_fill"
    :return:y
            TVM tensor
    """

    ori_dtype = x.dtype
    if x.dtype in ('int8',):
        x = tbe.cast_to(x, 'float16')
    target_dtype = x.dtype

    mask = tbe.cast_to(mask, x.dtype)

    if value.dtype != x.dtype:
        value = tbe.cast_to(value, x.dtype)

    x_shape = shape_util.shape_to_list(x.shape)
    mask_shape = shape_util.shape_to_list(mask.shape)
    value_shape = shape_util.shape_to_list(value.shape)
    # computer output shape
    x_shape, mask_shape, value_shape, target_shape = shape_util.unify_broadcast_shapes(
        [x_shape, mask_shape, value_shape])
    mask = tbe.broadcast(mask, target_shape)
    x = tbe.broadcast(x, target_shape)
    value = tbe.broadcast(value, target_shape)

    # gen mask: 1-mask
    tensor_ones = tbe.broadcast(tvm.const(1, target_dtype), target_shape)
    tensor_mask_sub = tbe.vsub(tensor_ones, mask)

    # do calculate
    tensor_mask_value = tbe.vmul(value, mask)
    tensor_x_mul = tbe.vmul(x, tensor_mask_sub)
    y = tbe.vadd(tensor_x_mul, tensor_mask_value)

    if y.dtype != ori_dtype:
        y = tbe.cast_to(y, ori_dtype)

    return y


@custom_info_register(CustomRegOp()
                      .input(0, "x")
                      .input(1, "mask")
                      .input(2, "value")
                      .attr("compute_type","required","int")
                      .output(0, "y")
                      .dtype_format(DataType.F32_Default, DataType.I8_Default, DataType.F32_Default, DataType.F32_Default)
                      .target("Ascend")
                      .get_op_info())
def masked_fill(x, mask, value, y, compute_type, kernel_name="masked_fill"):
    """
    :param x: dict
                    shape and dtype of tensor x input
    :param mask: dict
                    shape and dtype of tensor mask,
                    can be boardcast as shape as x
    :param value: dict
                    shape and dtype of value
    :param y: dict
                    the output of masked _fill
    :param kernel_name: str
                      kernel name, default value is "masked _fill"
    :return: none
    """

    x_shape = x.get("shape")
    x_dtype = x.get("dtype")
    x_dtype_lower = x_dtype.lower()

    mask_shape = mask.get("shape")
    mask_dtype = mask.get("dtype")

    value_shape = value.get("shape")
    value_dtype = value.get("dtype")
    value_dtype_lower = value_dtype.lower()

    # check dtype
    x_dtype_list = ("float16", "float32", "int8", "int32")
    para_check.check_dtype(x_dtype, x_dtype_list)

    mask_dtype_list = ("bool", "int8")
    para_check.check_dtype(mask_dtype, mask_dtype_list)

    if mask_dtype == "bool":
        mask_dtype = "int8"

    value_dtype_list = ("float16", "float32", "int8", "int32")
    para_check.check_dtype(value_dtype, value_dtype_list)

    # check shape
    para_check.check_shape(x_shape)
    para_check.check_shape(mask_shape)
    para_check.check_shape(value_shape)

    # check boardcast shape
    x_shape, mask_shape, out_shape = shape_util.broadcast_shapes(x_shape, mask_shape)
    para_check.check_shape(out_shape)

    # check kernel_name
    para_check.check_kernel_name(kernel_name)

    pos_mask_shape = tuple([1] * (len(x_shape) - len(mask_shape))) + tuple(mask_shape)
    pos_value = tuple([1] * (len(x_shape) - len(value_shape))) + tuple(value_shape)
    data_x = tvm.placeholder(x_shape, dtype=x_dtype_lower, name="data_x")

    data_mask = tvm.placeholder(pos_mask_shape, dtype=mask_dtype, name="data_mask")

    data_value = tvm.placeholder(pos_value, dtype=value_dtype_lower, name="data_value")

    if compute_type == 0:
        y = masked_fill_compute_0(data_x, data_mask, data_value, kernel_name)
    else:
        y = masked_fill_compute_1(data_x, data_mask, data_value, kernel_name)

    with tvm.target.cce():
        schedule = tbe.auto_schedule(y)

    config = {"name": kernel_name,
              "tensor_list": [data_x, data_mask, data_value, y]}
    tbe.build(schedule, config)


class MaskedFillCell(Cell):
    def __init__(self, compute_type):
        super(MaskedFillCell, self).__init__()
        # TBE with attr
        self.compute_type = compute_type
        self.masked_fill_op = ops.Custom(masked_fill, out_shape=lambda x, mask, value, _, : x,
                                         out_dtype=lambda x, mask, value, _, : x, func_type="tbe")

    def construct(self, x, mask, value):
        return self.masked_fill_op(x, mask, value, self.compute_type)


if __name__ == "__main__":
    x_shape = [28,4,1768,1768]
    mask_shape = [1,1,1768,1768]
    profiler = Profiler()
    net_0 = MaskedFillCell(0)
    net_1 = MaskedFillCell(1)
    x_arr = np.random.random(size=x_shape).astype("float32")
    mask_arr = np.random.randint(low=0,high=1,size=mask_shape).astype("int8")

    x_in = ms.Tensor(x_arr)
    mask_in = ms.Tensor(mask_arr)
    value_in = ms.Tensor(0.5,dtype=ms.float32)
    output_0 = net_0(x_in,mask_in,value_in)
    output_1 = net_1(x_in,mask_in,value_in)
    profiler.analyse()
    print(np.allclose(output_0.asnumpy(), output_1.asnumpy(), 0.1, 0.1))
