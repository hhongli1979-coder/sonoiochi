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
import os
import mindspore as ms
from mindspore import Tensor, context
from mindspore import ops, mint
from mindspore import dtype as mstype
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP


@test_utils.run_with_cell
def conv2d_forward_func(x, weight):
    return mint.nn.functional.conv2d(x, weight)


@test_utils.run_with_cell
def conv2d_backward_func(x, weight):
    return ops.grad(conv2d_forward_func, (0, 1))(x, weight)


def conv2d_nn(input, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
    op = mint.nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
    return op(input)

@test_utils.run_with_cell
def conv2d_forward_nn(input, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
    return conv2d_nn(input, in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)


@test_utils.run_with_cell
def conv2d_backward_nn(input, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
    return ops.grad(conv2d_forward_nn, (0))(input, in_channels, out_channels, kernel_size, stride=stride,
                                               padding=padding, bias=bias)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_conv2d_forward(mode):
    """
    Feature: Ops
    Description: test op conv2d
    Expectation: expect correct result.
    """
    os.environ["GRAPH_OP_RUN"] = "1"
    context.set_context(mode=mode)
    x = Tensor(np.ones([10, 32, 32, 32]), ms.bfloat16)
    weight = Tensor(np.ones([32, 32, 3, 3]), ms.bfloat16)
    output = conv2d_forward_func(x, weight)
    assert output.shape == (10, 32, 30, 30)

    x = Tensor(np.ones([10, 32, 32, 32]), ms.bfloat16)
    output = conv2d_forward_nn(x, 32, 32, 3)
    assert output.shape == (10, 32, 30, 30)

    x = Tensor(np.ones([10, 32, 32, 32]), ms.bfloat16)
    output = conv2d_forward_nn(x, 32, 32, 3, padding="same")
    assert output.shape == (10, 32, 32, 32)

    x = Tensor(np.ones([10, 32, 32, 32]), ms.bfloat16)
    output = conv2d_forward_nn(x, 32, 32, 3, padding="valid")
    assert output.shape == (10, 32, 30, 30)
    del os.environ["GRAPH_OP_RUN"]


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_conv2d_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op conv2d.
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)
    x = Tensor(np.ones([10, 32, 32, 32]), ms.bfloat16)
    weight = Tensor(np.ones([32, 32, 3, 3]), ms.bfloat16)
    grads = conv2d_backward_func(x, weight)
    dx, dw = grads
    print(f"dx: {dx.shape}\ndw: {dw.shape}")

    x = Tensor(np.ones([10, 32, 32, 32]), ms.bfloat16)
    grads = conv2d_backward_nn(x, 32, 32, 3)
    dx, dw = grads


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend910b_training
def test_ops_conv2d_dynamic():
    """
    Feature: Pyboost function.
    Description: Test function max_pool2d forward and backward with dynamic shape and rank.
    Expectation: Correct result.
    """
    x1 = ms.Tensor(np.arange(2 * 3 * 10 * 20).reshape((2, 3, 10, 20)), mstype.float32)
    in_channels1 = 1
    out_channels1 = 4
    kernel_size1 = 2
    stride1 = 2
    padding1 = 0
    bias1 = True

    x2 = ms.Tensor(np.arange(10 * 1 * 20 * 10).reshape((10, 1, 20, 10)), mstype.float32)
    in_channels2 = 2
    out_channels2 = 3
    kernel_size2 = 4
    stride2 = 2
    padding2 = 2
    bias2 = False

    TEST_OP(conv2d_forward_func,
            [[x1, in_channels1, out_channels1, kernel_size1, stride1, padding1, bias1],
             [x2, in_channels2, out_channels2, kernel_size2, stride2, padding2, bias2]], '', disable_input_check=True,
            disable_yaml_check=True)
