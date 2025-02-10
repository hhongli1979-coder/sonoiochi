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


class AddcmulNet(nn.Cell):
    def construct(self, tensor1, tensor2, value=1):
        out = x.addcmul(input, tensor1, tensor2, value=value)
        return out


class AddcmulExtNet(nn.Cell):
    def construct(self, tensor1, tensor2, *, value=1):
        out = x.addcmul_ext(input, tensor1, tensor2, value=value)
        return out


def _assert(res, expect, rtol=1e-4):
    np.testing.assert_allclose(res, expect, rtol)


def check_addcmul(input1, tensor11, tensor21, input2, tensor12, tensor22):
    net = AddcmulNet()
    res1 = net(input2, tensor12, tensor22, [2, 2, 2])
    expect1 = input1 + [2, 2, 2] * tensor11 * tensor21
    _assert(res1.asnumpy(), expect1)


def check_addcmul_ext(input1, tensor11, tensor21, input2, tensor12, tensor22):
    net = AddcmulExtNet()
    res = net(input2, tensor12, tensor22, value=2)
    expect = input1 + 2 * tensor11 * tensor21
    _assert(res.asnumpy(), expect)



def tensor_factory(nptype, mstype):
    input1 = Tensor(np.random.randn(2, 3), dtype=nptype)
    tensor11 = Tensor(np.random.randn(1,), dtype=nptype)
    tensor21 = Tensor(np.random.randn(1,), dtype=nptype)
    input2 = Tensor(np.random.randn(2, 3), dtype=mstype)
    tensor12 = Tensor(np.random.randn(1,), dtype=mstype)
    tensor22 = Tensor(np.random.randn(1,), dtype=mstype)
    return input1, tensor11, tensor21, input2, tensor12, tensor22


@arg_mark(
    plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend910b'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='unessential')
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
def test_add(mode):
    """
    Feature: Tensor.add.
    Description: Verify the result of add.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    input1, tensor11, tensor21, input2, tensor12, tensor22 = tensor_factory(np.float32, ms.float32)
    check_addcmul(input1, tensor11, tensor21, input2, tensor12, tensor22)


@arg_mark(
    plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend910b'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='unessential')
@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
def test_add_with_alpha(mode):
    """
    Feature: Tensor.add.
    Description: Verify the result of add.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    input1, tensor11, tensor21, input2, tensor12, tensor22 = tensor_factory(np.float32, ms.float32)
    check_addcmul_ext(input1, tensor11, tensor21, input2, tensor12, tensor22)
