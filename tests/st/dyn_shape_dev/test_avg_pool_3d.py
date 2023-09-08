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
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops
from mindspore import nn, mutable
from mindspore.ops import auto_generate as ops


class AvgPool3DNet(nn.Cell):
    def __init__(self):
        super(AvgPool3DNet, self).__init__()
        self.avg_pool_3d = ops.AvgPool3D(kernel_size = 1, strides = 1, pad_mode = "VALID", pad = 0, ceil_mode = False,
                                         count_include_pad = True, divisor_override = 0, data_format = "NCDHW")

    @ms.jit
    def construct(self, x):
        return self.avg_pool_3d(x)


class AvgPool3DCreateInstanceNet(nn.Cell):
    def construct(self, x, kernel_size, strides, pad_mode, pad, ceil_mode,
                  count_include_pad, divisor_override, data_format):
        op = ops.AvgPool3D(kernel_size, strides, pad_mode, pad, ceil_mode,
                           count_include_pad, divisor_override, data_format)
        return op(x)


def test_avg_pool_3d_with_constant_args():
    """
    Feature: DynamicShape.
    Description: Test AvgPool3D with constant arguments.
    Expectation: No exception.
    """
    ms.context.set_context(precompile_only=True)
    x = ms.Tensor(np.arange(1 * 3 * 3 * 4 * 4).reshape(1, 3, 3, 4, 4), ms.float32)
    net = AvgPool3DNet()
    out = net(x)
    print("out:", out)


def test_avg_pool_3d_with_variable_args():
    """
    Feature: DynamicShape.
    Description: Test AvgPool3D with variable arguments.
    Expectation: No exception.
    """
    ms.context.set_context(precompile_only=True)
    x = ms.Tensor(np.arange(1 * 3 * 3 * 4 * 4).reshape(1, 3, 3, 4, 4), ms.float32)
    net = AvgPool3DCreateInstanceNet()
    out = net(x, mutable(1), mutable(1), "VALID", 0, False, True, 0, "NCDHW")
    print("out:", out)
