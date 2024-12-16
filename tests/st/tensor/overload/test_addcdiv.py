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

import pytest
import numpy as np
import mindspore as ms
import mindspore.nn as nn
from tests.mark_utils import arg_mark


class AddcdivNet(nn.Cell):
    def construct(self, input, tensor1, tensor2, *, value):
        out = input.addcdiv(tensor1, tensor2, value=value)
        return out


def _assert(res, expect, rtol=1e-4):
    np.testing.assert_allclose(res, expect, rtol)


def check_addcdiv_scalar(input_a, tensor1_a, tensor2_a, input_b, tensor1_b, tensor2_b):
    net = AddcdivNet()
    value = ms.Tensor([[2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],dtype=ms.float32)
    res = net(input_a, tensor1_a, tensor2_a, value=2)
    expect = input_b + tensor1_b / tensor2_b * 2
    _assert(res, expect)

def check_addcdiv_tensor(input_a, tensor1_a, tensor2_a, input_b, tensor1_b, tensor2_b):
    net = AddcdivNet()
    res = net(input_a, tensor1_a, tensor2_a, value=2)
    expect = input_b + tensor1_b / tensor2_b * 2
    _assert(res, expect)

def tensor_factory():
    input_a = np.array(np.arange(20).reshape((10, 2)), dtype=np.float32)
    tensor1_a = np.array(np.arange(20).reshape((10, 2)), dtype=np.float32)
    tensor2_a = np.array(np.arange(20).reshape((10, 2)), dtype=np.float32)
    input_b = ms.Tensor(input_a, dtype=ms.float32)
    tensor1_b = ms.Tensor(tensor1_a, dtype=ms.float32)
    tensor2_b = ms.Tensor(tensor2_a, dtype=ms.float32)
    return input_a, tensor1_a, tensor2_a, input_b, tensor1_b, tensor2_b


@arg_mark(
    plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend910b'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='unessential')
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
def test_addcdiv_tensor(mode):
    """
    Feature: Tensor.addcdiv.
    Description: Verify the result of add.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    input_a, tensor1_a, tensor2_a, input_b, tensor1_b, tensor2_b = tensor_factory()
    check_addcdiv_tensor(input_a, tensor1_a, tensor2_a, input_b, tensor1_b, tensor2_b)


@arg_mark(
    plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend', 'platform_ascend910b'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='unessential')
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE])
def test_addcdiv_scalar(mode):
    """
    Feature: Tensor.addcdiv.
    Description: Verify the result of add.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    input_a, tensor1_a, tensor2_a, input_b, tensor1_b, tensor2_b = tensor_factory()
    check_addcdiv_scalar(input_a, tensor1_a, tensor2_a, input_b, tensor1_b, tensor2_b)
