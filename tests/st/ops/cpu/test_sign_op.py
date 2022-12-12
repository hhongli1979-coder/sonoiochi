# Copyright 2020-2022 Huawei Technologies Co., Ltd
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

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.common import dtype as mstype

context.set_context(mode=context.GRAPH_MODE, device_target='CPU')


class OpNetWrapper(nn.Cell):
    def __init__(self, op):
        super(OpNetWrapper, self).__init__()
        self.op = op

    def construct(self, *inputs):
        return self.op(*inputs)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_sign_float32():
    op = P.Sign()
    op_wrapper = OpNetWrapper(op)

    input_x = Tensor(np.array([[2.0, 0.0, -1.0]]).astype(np.float32))
    outputs = op_wrapper(input_x)

    print(outputs)
    assert np.allclose(outputs.asnumpy(), [[1., 0., -1.]])


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_sign_int32():
    op = P.Sign()
    op_wrapper = OpNetWrapper(op)

    input_x = Tensor(np.array([[20, 0, -10]]).astype(np.int32))
    outputs = op_wrapper(input_x)

    print(outputs)
    assert np.allclose(outputs.asnumpy(), [[1, 0, -1]])


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_sign_float64():
    """
    Feature: ALL To ALL
    Description: test cases for Sign of float64
    Expectation: the result match to numpy
    """
    op = P.Sign()
    op_wrapper = OpNetWrapper(op)

    input_x = Tensor(np.array([[2.0, 0.0, -1.0]]).astype(np.float64))
    outputs = op_wrapper(input_x)

    print(outputs)
    assert np.allclose(outputs.asnumpy(), [[1., 0., -1.]])


class SignFuncNet(nn.Cell):
    def construct(self, x):
        return F.sign(x)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_sign_functional_api_modes(mode):
    """
    Feature: Test sign functional api.
    Description: Test sign functional api for Graph and PyNative modes.
    Expectation: The result match to the expect value.
    """
    context.set_context(mode=mode, device_target="CPU")
    x = Tensor([2.0, 0.0, -1.0], mstype.float32)
    net = SignFuncNet()
    output = net(x)
    expected = np.array([1., 0., -1.], np.float32)
    np.testing.assert_array_equal(output.asnumpy(), expected)
