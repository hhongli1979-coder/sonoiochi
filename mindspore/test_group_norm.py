# !/usr/bin/env python3
# -*- coding: UTF-8 -*-
import numpy as np
import mindspore as ms
import mindspore.ops as ops
from mindspore.nn import Cell
from mindspore.nn import GroupNorm as GroupNormV1
from mindspore.ops import DataType, CustomRegOp, custom_info_register
from mindspore._checkparam import Validator as validator
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer

from group_norm_layer_c import group_norm as _group_norm


ms.set_context(device_target="Ascend")


# 算子实现，注册算子信息
@custom_info_register(CustomRegOp() \
                      .input(0, "x") \
                      .input(1, "gamma") \
                      .input(2, "beta") \
                      .output(0, "y") \
                      .attr("num_groups","required","int") \
                      .attr("eps","required","float") \
                      .dtype_format(DataType.F32_5HD, DataType.F32_Default, DataType.F32_Default, DataType.F32_5HD) \
                      .target("Ascend") \
                      .get_op_info())  # noqa
def group_norm(x, gamma, beta, y, num_groups, eps=0.00001, kernel_name="group_norm"):
    """
    GroupNorm operator
    """
    _group_norm(x, gamma, beta, y, num_groups, eps, kernel_name)
    return y


class GroupNorm(Cell):
    """GroupNorm definition"""
    def __init__(self, num_groups, num_channels, eps=1e-05, affine=True, gamma_init='ones', beta_init='zeros'):
        """Initialize GroupNorm."""
        super(GroupNorm, self).__init__()
        self.num_groups = validator.check_positive_int(num_groups, "num_groups", self.cls_name)
        self.num_channels = validator.check_positive_int(num_channels, "num_channels", self.cls_name)
        if num_channels % num_groups != 0:
            raise ValueError(f"For '{self.cls_name}', the 'num_channels' should be divided by 'num_groups', "
                             f"but got 'num_channels': {num_channels}, 'num_groups': {num_groups}.")
        self.eps = validator.check_value_type('eps', eps, (float,), type(self).__name__)
        self.affine = validator.check_bool(affine, arg_name="affine", prim_name=self.cls_name)

        self.gamma = Parameter(initializer(
            gamma_init, num_channels), name="gamma", requires_grad=affine)
        self.beta = Parameter(initializer(
            beta_init, num_channels), name="beta", requires_grad=affine)

        self.group_norm = ops.Custom(
            group_norm,
            out_shape=lambda x, gamma, beta, ngroups, eps: x,
            out_dtype=lambda x, gamma, beta, ngroups, eps: x,
            func_type="tbe"
        )

    def construct(self, x):
        res = self.group_norm(x, self.gamma, self.beta, self.num_groups, self.eps)
        return res

    def extend_repr(self):
        return 'num_groups={}, num_channels={}'.format(self.num_groups, self.num_channels)


if __name__ == "__main__":
    # 定义tbe类型的自定义算子
    batch_num = 4
    channels = 256
    in_height = 24
    in_width = 32
    x = np.random.randn(batch_num, channels, in_height, in_width).astype("float32")
    x = ms.Tensor(x)

    num_groups = 32
    num_channels = 256
    eps = 1e-5

    gnr = GroupNormV1(num_groups=num_groups, num_channels=num_channels, eps=eps)
    output = gnr(x)

    gn = GroupNorm(num_groups=num_groups, num_channels=num_channels, eps=eps)
    output2 = gn(x)

    print(np.allclose(output.asnumpy(), output2.asnumpy(), rtol=1e-5, atol=1e-5))

