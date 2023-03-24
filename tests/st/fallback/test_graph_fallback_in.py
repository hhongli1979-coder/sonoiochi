# Copyright 2022-2023 Huawei Technologies Co., Ltd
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
""" test in operator that using jit fallback """

import pytest

from mindspore import context
from mindspore import Tensor
import mindspore.nn as nn

context.set_context(mode=context.GRAPH_MODE)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_tuple_in_tuple():
    """
    Feature: JIT Fallback
    Description: Support in.
    Expectation: No exception.
    """
    class InNet(nn.Cell):
        def construct(self):
            x = (1, 2)
            y = ((1, 2), 3)
            return x in y
    net = InNet()
    res = net()
    assert res


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_tuple_not_in_tuple():
    """
    Feature: JIT Fallback
    Description: Support in.
    Expectation: No exception.
    """
    class InNet(nn.Cell):
        def construct(self):
            x = (1, 3)
            y = ((1, 2), 3)
            return x in y
    net = InNet()
    res = net()
    assert not res


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_tuple_of_tuple_in_tuple():
    """
    Feature: JIT Fallback
    Description: Support in.
    Expectation: No exception.
    """
    class InNet(nn.Cell):
        def construct(self):
            x = ((1, 2), (3, 4))
            y = ((1, 2), ((1, 2), (3, 4)))
            return x in y
    net = InNet()
    res = net()
    assert res


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_tuple_of_tensor_in_tuple():
    """
    Feature: JIT Fallback
    Description: Support in.
    Expectation: No exception.
    """
    class InNet(nn.Cell):
        def construct(self):
            x = (Tensor(1), Tensor(2))
            y = ((1, 2), (Tensor(1), Tensor(2)))
            return x in y
    net = InNet()
    res = net()
    assert res


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_in_list():
    """
    Feature: JIT Fallback
    Description: Support in.
    Expectation: No exception.
    """
    class InNet(nn.Cell):
        def construct(self):
            x = [1, 2]
            y = [[1, 2], 3]
            return x in y
    net = InNet()
    res = net()
    assert res


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_not_in_list():
    """
    Feature: JIT Fallback
    Description: Support in.
    Expectation: No exception.
    """
    class InNet(nn.Cell):
        def construct(self):
            x = [1, 3]
            y = [[1, 2], 3]
            return x in y
    net = InNet()
    res = net()
    assert not res


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_of_list_in_list():
    """
    Feature: JIT Fallback
    Description: Support in.
    Expectation: No exception.
    """
    class InNet(nn.Cell):
        def construct(self):
            x = [[1, 2], [3, 4]]
            y = [[1, 2], [[1, 2], [3, 4]]]
            return x in y
    net = InNet()
    res = net()
    assert res


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_of_tensor_in_list():
    """
    Feature: JIT Fallback
    Description: Support in.
    Expectation: No exception.
    """
    class InNet(nn.Cell):
        def construct(self):
            x = [Tensor(1), Tensor(2)]
            y = [(1, 2), (Tensor(1), Tensor(2))]
            return x in y
    net = InNet()
    res = net()
    assert res


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_for_in_tuple():
    """
    Feature: JIT Fallback
    Description: Support in.
    Expectation: No exception.
    """
    class InNet(nn.Cell):
        def construct(self):
            x = 0
            y = ((1, 2), (1, 2), (3, 4))
            for tup in y:
                x = x + tup[0] + tup[1]
            return x
    net = InNet()
    res = net()
    assert res == 13


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_if_in_tuple():
    """
    Feature: JIT Fallback
    Description: Support in.
    Expectation: No exception.
    """
    class InNet(nn.Cell):
        def construct(self):
            x = [[1, 2], [3, 4]]
            y = [[1, 2], [[1, 2], [3, 4]]]
            if x in y:
                return True
            return False
    net = InNet()
    res = net()
    assert res
