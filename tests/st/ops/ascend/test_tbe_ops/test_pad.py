# Copyright 2019-2022 Huawei Technologies Co., Ltd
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
import mindspore.context as context
import mindspore.ops as ops
import mindspore.nn as nn
from mindspore import Tensor


class FuncNet(nn.Cell):
    def construct(self, x, paddings):
        return ops.pad(x, paddings)


class ConstFuncNet(nn.Cell):
    def __init__(self, paddings):
        super(ConstFuncNet, self).__init__()
        self.paddings = paddings

    def construct(self, x):
        return ops.pad(x, self.paddings)


def run_case(x, paddings, expect):
    net = FuncNet()
    out_ms = net(x, paddings)
    assert np.allclose(expect, out_ms.asnumpy())


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_paddings_tuple():
    """
    Feature: test ops.pad
    Description: paddings is tuple
    Expectation: the result match with numpy result.
    """
    x = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32)
    paddings = ((1, 1), (1, 1))
    expect = np.pad(x, paddings, "constant", constant_values=0)
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    run_case(Tensor(x), paddings, expect)
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    run_case(Tensor(x), paddings, expect)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_paddings_tensor():
    """
    Feature: test ops.pad
    Description: paddings is tensor
    Expectation: the result match with numpy result.
    """
    x = np.array([[1, 1, 1], [2, 2, 2]], dtype=np.float16)
    paddings = ((0, 1), (1, 0))
    expect = np.pad(x, paddings, "constant", constant_values=0)
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    run_case(Tensor(x), Tensor(paddings), expect)
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    run_case(Tensor(x), Tensor(paddings), expect)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_paddings_const_tensor():
    """
    Feature: test ops.pad
    Description: paddings is const tensor
    Expectation: the result match with numpy result.
    """
    x = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float16)
    paddings = ((1, 0), (0, 1))
    expect = np.pad(x, paddings, "constant", constant_values=0)

    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    net = ConstFuncNet(Tensor(paddings))
    out_ms = net(Tensor(x))
    assert np.allclose(expect, out_ms.asnumpy())

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    net = ConstFuncNet(Tensor(paddings))
    out_ms = net(Tensor(x))
    assert np.allclose(expect, out_ms.asnumpy())
