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
import os
import numpy as np
import pytest

import mindspore as ms
from mindspore import context, nn, Tensor, ops
from mindspore.common.np_dtype import bfloat16
from mindspore._c_expression import MSContext


class AddNet(nn.Cell):
    def construct(self, x, y):
        return x + y


class SubNet(nn.Cell):
    def construct(self, x, y):
        return x - y


class EqualNet(nn.Cell):
    def construct(self, x, y):
        return x == y


class LessNet(nn.Cell):
    def construct(self, x, y):
        return x < y


class MulNet(nn.Cell):
    def construct(self, x, y):
        return x * y


class RealDivNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.realDiv = ops.RealDiv()

    def construct(self, x, y):
        return self.realDiv(x, y)


def elewise_net(x_shape, y_shape, dtype, func_name, is_dyn=False):
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})

    x = np.random.randn(*x_shape).astype(dtype)
    y = np.random.randn(*y_shape).astype(dtype)
    if MSContext.get_instance().get_ascend_soc_version() == "ascend310p" and func_name in "RealDiv":
        x= np.absolute(x) % 65500
        y= np.absolute(y) % 65500

    net = None
    expected = None
    if func_name == "Add":
        net = AddNet()
        expected = x + y
    elif func_name == "Sub":
        net = SubNet()
        expected = x - y
    elif func_name == "Mul":
        net = MulNet()
        expected = x * y
    elif func_name == "RealDiv":
        net = RealDivNet()
        expected = x / y
    elif func_name == "Equal":
        net = EqualNet()
        expected = x == y
    elif func_name == "Less":
        net = LessNet()
        expected = x < y
    else:
        raise TypeError("Unsupported test function")


    if is_dyn:
        # test dynamic shape
        x_dyn = Tensor(shape=[None] * len(x_shape), dtype=Tensor(x).dtype)
        y_dyn = Tensor(shape=[None] * len(y_shape), dtype=Tensor(y).dtype)
        net.set_inputs(x_dyn, y_dyn)

    output = net(Tensor(x), Tensor(y)) 

    if dtype == bfloat16:
        output = output.astype(ms.float32)
        expected = expected.astype(np.float32)
    np.testing.assert_array_almost_equal(output.asnumpy(), expected)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.parametrize('func_name', ["Add", "Sub", "Mul", "RealDiv", "Equal", "Less"])
@pytest.mark.parametrize('is_dyn', [False, True])
def test_elewise_nobroadcast(func_name, is_dyn):
    """
    Feature: test add operator
    Description: test add.
    Expectation: the result is correct
    """
    x_shape = (1024, 1664)
    y_shape = (1024, 1664)
    dtype = np.float16
    elewise_net(x_shape, y_shape, dtype, func_name, is_dyn)

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.parametrize('func_name', ["Add", "Sub", "Mul", "RealDiv", "Equal", "Less"])
@pytest.mark.parametrize('is_dyn', [False, True])
def test_elewise_broadcast_1(func_name, is_dyn):
    """
    Feature: test add operator
    Description: test add.
    Expectation: the result is correct
    """
    x_shape = (1024, 1664)
    y_shape = (1664,)
    dtype = np.float16
    elewise_net(x_shape, y_shape, dtype, func_name, is_dyn)

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.parametrize('func_name', ["Add", "Sub", "Mul", "RealDiv", "Equal", "Less"])
@pytest.mark.parametrize('is_dyn', [False, True])
def test_elewise_broadcast_2(func_name, is_dyn):
    """
    Feature: test elewise operators
    Description: test elewise op with broadcast axes
    Expectation: the result is correct
    """
    x_shape = (32, 1, 1664)
    y_shape = (1, 1024, 1664)
    dtype = np.float16
    elewise_net(x_shape, y_shape, dtype, func_name, is_dyn)

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
@pytest.mark.parametrize('func_name', ["Add", "Sub", "Mul"])
@pytest.mark.parametrize('dtype', [bfloat16])
@pytest.mark.parametrize('is_dyn', [False, True])
def test_elewise_broadcast_2_bf16(func_name, dtype, is_dyn):
    """
    Feature: test elewise operators
    Description: test elewise op with broadcast axes in bf16
    Expectation: the result is correct
    """
    x_shape = (32, 1, 1664)
    y_shape = (1, 1024, 1664)
    elewise_net(x_shape, y_shape, dtype, func_name, is_dyn)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.parametrize('is_dyn', [False, True])
def test_sub_int64(is_dyn):
    """
    Feature: test sub operator.
    Description: test sub.
    Expectation: the result is correct
    """
    x_shape = (1,)
    y_shape = (1,)
    dtype = np.int64
    elewise_net(x_shape, y_shape, dtype, "Sub", is_dyn)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.parametrize('is_dyn', [False, True])
def test_equal_fp32(is_dyn):
    """
    Feature: test equal operator.
    Description: test equal.
    Expectation: the result is correct
    """
    x_shape = (1,)
    y_shape = (1,)
    dtype = np.float32
    elewise_net(x_shape, y_shape, dtype, "Equal", is_dyn)
