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
from mindspore import nn
from mindspore.ops import auto_generate as ops


class AvgPool3DGradNet(nn.Cell):
    def __init__(self):
        super(AvgPool3DGradNet, self).__init__()
        self.avg_pool_3d_grad = ops.AvgPool3DGrad(kernel_size = 1, strides = 1, pad = 0, ceil_mode = False,
                                                  count_include_pad = True, divisor_override = 0,
                                                  data_format = "NCDHW", pad_mode = "VALID")

    @ms.jit
    def construct(self, origin_input_shape, grads):
        return self.avg_pool_3d_grad(origin_input_shape, grads)


def test_avg_pool_3d_grad():
    """
    Feature: DynamicShape.
    Description: Test AvgPool3DGrad with constant variable.
    Expectation: No exception.
    """
    ms.context.set_context(precompile_only=True)
    origin_input_shape = [1, 3, 3, 4, 4]
    grads = ms.Tensor(np.arange(1 * 3 * 3 * 4 * 4).reshape(1, 3, 3, 4, 4), ms.float32)
    net = AvgPool3DGradNet(origin_input_shape, grads)
    out = net(x)
    print("out:", out)


