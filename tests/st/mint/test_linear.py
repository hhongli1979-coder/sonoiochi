# Copyright 2024 Huawei Technologies Co., Ltd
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

import numpy as np
import pytest

import mindspore as ms
import mindspore.mint.nn as mnn
from mindspore import Tensor, context
from tests.mark_utils import arg_mark
from tests.st.ops.ops_binary_cases import ops_binary_cases, OpsBinaryCase


def linear_forward_func(in_features, out_features, weight, bias, input):
    net = mnn.Linear(in_features, out_features, weight_init=weight, bias_init=bias)
    return net(input)


def linear_backward_func(in_features, out_features, weight, bias, input):
    net = mnn.Linear(in_features, out_features, weight_init=weight, bias_init=bias)
    weights = net.trainable_params()
    grad_fn = ms.grad(net, grad_position=0, weights=weights)
    return grad_fn(input)


def mint_linear_binary_compare(input_binary_data, output_binary_data, mode):
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == "KBK":
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input = Tensor(input_binary_data[0])
    weight = Tensor(input_binary_data[1])
    bias = Tensor(input_binary_data[2])

    output = linear_forward_func(100, 50, weight, bias, input)
    assert np.allclose(output.asnumpy(), output_binary_data[0], 1e-04, 1e-04)

    grad_input, grad_params = linear_backward_func(100, 50, weight, bias, input)
    assert np.allclose(grad_input.asnumpy(), output_binary_data[1], 1e-04, 1e-04)
    assert np.allclose(grad_params[0].asnumpy(), output_binary_data[2], 1e-04, 1e-04)
    assert np.allclose(grad_params[1].asnumpy(), output_binary_data[3], 1e-04, 1e-04)


@ops_binary_cases(
    OpsBinaryCase(
        input_info=[
            ((100, 100, 100), np.float32),
            ((50, 100), np.float32),
            ((50,), np.float32),
        ],
        output_info=[
            ((100, 100, 50), np.float32),
            ((100, 100, 100), np.float32),
            ((50, 100), np.float32),
            ((50,), np.float32),
        ],
        extra_info="auto_drive",
    )
)
def mint_linear_binary_case1(input_binary_data=None, output_binary_data=None, mode="pynative"):
    mint_linear_binary_compare(input_binary_data, output_binary_data, mode)


@arg_mark(
    plat_marks=["platform_ascend"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_mint_nn_linear_binary_cases(mode):
    """
    Feature: mint.nn.Linear
    Description: Verify the result of Linear
    Expectation: success
    """
    mint_linear_binary_case1(mode=mode)
