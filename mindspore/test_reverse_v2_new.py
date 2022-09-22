# !/usr/bin/env python3
# -*- coding: UTF-8 -*-
import numpy as np
import mindspore as ms
import mindspore.ops as ops
from mindspore.nn import Cell
from mindspore.ops import DataType, CustomRegOp, custom_info_register
from tbe_reverse_v2_new import ReverseExt2

ms.set_context(device_target="Ascend")
# 算子实现，注册算子信息


@custom_info_register(CustomRegOp()
                      .input(0, "x")
                      .output(0, "y")
                      .attr("axis", "required", "listInt")
                      .dtype_format(DataType.F32_Default, DataType.F32_Default)
                      .dtype_format(DataType.F16_Default, DataType.F16_Default)
                      .target("Ascend")
                      .get_op_info())
def reverse_v2_new(x, y, axis, kernel_name="reverse_v2_new"):
    """
    reverse_v2_new operator
    """
    shape_x = x.get("shape")
    dtype_x = x.get("dtype")
    obj = ReverseExt2(shape_x, dtype_x, axis, kernel_name)

    return obj.op_run()


class ReverseV2NewCell(Cell):
    def __init__(self, axis):
        super(ReverseV2NewCell, self).__init__()
        # TBE with attr
        self.axis = axis
        self.reverse_new_op = ops.Custom(reverse_v2_new, out_shape=lambda x, _, : x,
                                         out_dtype=lambda x, _, : x, func_type="tbe")

    def construct(self, x):
        return self.reverse_new_op(x, self.axis)


if __name__ == "__main__":
    axis = [3]
    shapes = [
        (1, 1, 6, 14),
        (1, 1, 12, 28),
        (1, 1, 24, 56),
        (1, 1, 48, 112),
        (1, 1, 96, 224),
        (1, 17, 6, 14),
        (1, 17, 12, 28),
        (1, 17, 24, 56),
        (1, 17, 48, 112),
        (1, 17, 96, 224),
        (1, 1530, 6, 14),
        (1, 1530, 12, 28),
        (1, 1530, 24, 56),
        (1, 1530, 48, 112),
        (1, 1530, 96, 224)
    ]
    net = ReverseV2NewCell(axis)
    op_old = ops.ReverseV2(axis=axis)
    for test_shape in shapes:
        features_in = ms.Tensor(np.random.random(size=test_shape).astype("float32"))
        output = net(features_in)
        old_out = op_old(features_in)
        print(np.allclose(output.asnumpy(), old_out.asnumpy(), 0.1, 0.1))
