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
from tests.st.utils import test_utils

import mindspore as ms
from mindspore import Tensor, context
from mindspore import ops


def conv2d(x, weight, out_channel=32, kernel_size=3, mode=1, pad_mode="valid", pad=0, stride=1, dilation=1, group=1,
           data_format="NCHW"):
    op = ops.Conv2D(out_channel=out_channel, kernel_size=kernel_size, mode=mode, pad_mode=pad_mode, pad=pad,
                    stride=stride, dilation=dilation, group=group, data_format=data_format)
    return op(x, weight)


@test_utils.run_with_cell
def conv2d_forward_func(x, weight, out_channel=32, kernel_size=3, mode=1, pad_mode="valid", pad=0, stride=1, dilation=1,
                        group=1, data_format="NCHW"):
    return conv2d(x, weight, out_channel=out_channel, kernel_size=kernel_size, mode=mode, pad_mode=pad_mode, pad=pad,
                  stride=stride, dilation=dilation, group=group, data_format=data_format)


@test_utils.run_with_cell
def conv2d_backward_func(x, weight, out_channel, kernel_size, mode, pad_mode, pad, stride, dilation, group,
                         data_format):
    return ops.grad(conv2d_forward_func, (0, 1))(x, weight, out_channel, kernel_size, mode, pad_mode, pad, stride,
                                                 dilation, group, data_format)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_conv2d_normal(mode):
    """
    Feature: Ops
    Description: test op conv2d
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)
    x = Tensor(np.ones([64, 448, 64, 64]), ms.bfloat16)
    weight = Tensor(np.ones([448, 448, 3, 3]), ms.bfloat16)
    out_channel = 448
    kernel_size = 3
    mode = 1
    pad_mode = "pad"
    pad = 1
    stride = 1
    dilation = 1
    group = 1
    data_format = "NCHW"

    output = conv2d_forward_func(x, weight, out_channel, kernel_size, mode, pad_mode, pad, stride, dilation, group,
                                 data_format)
    assert output.shape == (64, 448, 64, 64)
    grads = conv2d_backward_func(x, weight, out_channel, kernel_size, mode, pad_mode, pad, stride, dilation, group,
                                 data_format)
    dx, dw = grads
    print(f"dx: {dx}\ndw: {dw}")


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_conv2d_bf16(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op conv2d.
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)
    x = Tensor(np.ones([64, 448, 16, 16]), ms.bfloat16)
    weight = Tensor(np.ones([448, 448, 3, 3]), ms.bfloat16)
    out_channel = 448
    kernel_size = 3
    mode = 1
    pad_mode = "pad"
    pad = 1
    stride = 1
    dilation = 1
    group = 1
    data_format = "NCHW"

    output = conv2d_forward_func(x, weight, out_channel, kernel_size, mode, pad_mode, pad, stride, dilation, group,
                                 data_format)
    assert output.shape == (64, 448, 16, 16)
