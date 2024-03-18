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

from mindspore import context, nn, Tensor, ops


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


def elewise_net(x_shape, y_shape, dtype, func_name):
    os.environ['GRAPH_OP_RUN'] = "1"
    os.environ["MS_ENABLE_INTERNAL_KERNELS"] = "on"
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

    x = np.random.randn(*x_shape).astype(dtype)
    y = np.random.randn(*y_shape).astype(dtype)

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

    output = net(Tensor(x), Tensor(y))

    del os.environ['GRAPH_OP_RUN']
    del os.environ["MS_ENABLE_INTERNAL_KERNELS"]

    np.testing.assert_array_almost_equal(output.asnumpy(), expected)


def add_net(x_shape, y_shape, dtype):
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

    x = np.random.randn(*x_shape).astype(dtype)
    y = np.random.randn(*y_shape).astype(dtype)

    net = AddNet()
    output = net(Tensor(x), Tensor(y))
    expected = x + y

    np.testing.assert_array_almost_equal(output.asnumpy(), expected)


def sub_net(x_shape, y_shape, dtype):
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

    x = np.random.randn(*x_shape).astype(dtype)
    y = np.random.randn(*y_shape).astype(dtype)

    net = SubNet()
    output = net(Tensor(x), Tensor(y))
    expected = x - y

    np.testing.assert_array_almost_equal(output.asnumpy(), expected)


def equal_net(x_shape, y_shape, dtype):
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

    x = np.random.randn(*x_shape).astype(dtype)
    y = np.random.randn(*y_shape).astype(dtype)

    net = EqualNet()
    output = net(Tensor(x), Tensor(y))
    expected = x == y

    np.testing.assert_array_almost_equal(output.asnumpy(), expected)


def less_net(x_shape, y_shape, dtype):
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

    x = np.random.randn(*x_shape).astype(dtype)
    y = np.random.randn(*y_shape).astype(dtype)

    net = LessNet()
    output = net(Tensor(x), Tensor(y))
    expected = x < y

    np.testing.assert_array_almost_equal(output.asnumpy(), expected)


def mul_net(x_shape, y_shape, dtype):
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

    x = np.random.randn(*x_shape).astype(dtype)
    y = np.random.randn(*y_shape).astype(dtype)

    net = MulNet()
    output = net(Tensor(x), Tensor(y))
    expected = x * y

    np.testing.assert_array_almost_equal(output.asnumpy(), expected)


def realdiv_net(x_shape, y_shape, dtype):
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

    x = np.random.randn(*x_shape).astype(dtype)
    y = np.random.randn(*y_shape).astype(dtype)

    net = RealDivNet()
    output = net(Tensor(x), Tensor(y))
    expected = x / y

    np.testing.assert_array_almost_equal(output.asnumpy(), expected)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('func_name', ["Add", "Sub", "Mul", "RealDiv", "Equal", "Less"])
def test_elewise_nobroadcast(func_name):
    """
    Feature: test elewise operator
    Description: test elewise op with no broadcast
    Expectation: the result is correct
    """
    x_shape = (1024, 1664)
    y_shape = (1024, 1664)
    dtype = np.float16
    elewise_net(x_shape, y_shape, dtype, func_name)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('func_name', ["Add", "Sub", "Mul", "RealDiv", "Equal", "Less"])
def test_elewise_broadcast_1(func_name):
    """
    Feature: test elewise operator
    Description: test elewise op with 1 broadcast axis
    Expectation: the result is correct
    """
    x_shape = (1024, 1664)
    y_shape = (1664,)
    dtype = np.float16
    elewise_net(x_shape, y_shape, dtype, func_name)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('func_name', ["Add", "Sub", "Mul", "RealDiv", "Equal", "Less"])
def test_elewise_broadcast_2(func_name):
    """
    Feature: test elewise operator
    Description: test elewise op with two broadcast axes
    Expectation: the result is correct
    """
    x_shape = (32, 1, 1664)
    y_shape = (1, 1024, 1664)
    dtype = np.float16
    elewise_net(x_shape, y_shape, dtype, func_name)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
def test_sub_int64():
    """
    Feature: test sub operator.
    Description: test sub op with int64 inputs.
    Expectation: the result is correct
    """
    x_shape = (1,)
    y_shape = (1,)
    dtype = np.int64
    elewise_net(x_shape, y_shape, dtype, func_name="Sub")


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
def test_equal_fp32():
    """
    Feature: test equal operator.
    Description: test equal op with fp32 inputs.
    Expectation: the result is correct
    """
    x_shape = (1,)
    y_shape = (1,)
    dtype = np.float32
    elewise_net(x_shape, y_shape, dtype, func_name="Equal")
