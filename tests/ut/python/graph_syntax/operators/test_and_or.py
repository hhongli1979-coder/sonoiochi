# Copyright 2022 Huawei Technologies Co., Ltd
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
""" test bitwise operator """
import numpy as np
import pytest
import mindspore.nn as nn
from mindspore import context, jit, Tensor

context.set_context(mode=context.GRAPH_MODE)


def test_jit_and_different_type_variable_tensor():
    """
    Feature: graph and syntax
    Description: Test and syntax in graph mode.
    Expectation: No exception.
    """
    @jit
    def foo(x, y):
        return x and y

    with pytest.raises(TypeError) as error_info:
        foo(Tensor([1]), Tensor([1.0]))
    assert "The left and right operands of 'and', 'or' must be consistent with" in str(error_info.value)


def test_jit_and_constant_and_variable_tensor_2():
    """
    Feature: graph and syntax
    Description: Test and syntax in graph mode.
    Expectation: No exception.
    """
    @jit
    def foo(x):
        y = Tensor([2.0])
        return x and y

    with pytest.raises(TypeError) as error_info:
        foo(Tensor([1]))
    assert "The left and right operands of 'and', 'or' must be consistent with" in str(error_info.value)


def test_cell_and_different_type_variable_tensor():
    """
    Feature: graph and syntax
    Description: Test and syntax in graph mode.
    Expectation: No exception.
    """
    
    class AndOperationNet1(nn.Cell):
        def __init__(self):
            super(AndOperationNet1, self).__init__()

        def construct(self, x, y):
            out = x and y
            return out
    
    x = Tensor([1])
    y = Tensor([1.0])
    net = AndOperationNet1()
    with pytest.raises(TypeError) as error_info:
        net(x, y)
    assert "The left and right operands of 'and', 'or' must be consistent with" in str(error_info.value)


def test_jcell_and_constant_and_variable_tensor_2():
    """
    Feature: graph and syntax
    Description: Test and syntax in graph mode.
    Expectation: No exception.
    """
    class AndOperationNet2(nn.Cell):
        def __init__(self):
            super(AndOperationNet2, self).__init__()

        def construct(self, x, y):
            out = x and Tensor([1.0])
            return out
    
    x = Tensor([1])
    net = AndOperationNet2()
    with pytest.raises(TypeError) as error_info:
        net(x)
    assert "The left and right operands of 'and', 'or' must be consistent with" in str(error_info.value)


def test_jit_or_different_type_variable_tensor():
    """
    Feature: graph and syntax
    Description: Test and syntax in graph mode.
    Expectation: No exception.
    """
    @jit
    def foo(x, y):
        return x or y

    with pytest.raises(TypeError) as error_info:
        foo(Tensor([1]), Tensor([1.0]))
    assert "The left and right operands of 'and', 'or' must be consistent with" in str(error_info.value)


def test_jit_or_constant_and_variable_tensor_2():
    """
    Feature: graph and syntax
    Description: Test and syntax in graph mode.
    Expectation: No exception.
    """
    @jit
    def foo(x):
        y = Tensor([2.0])
        return x or y

    with pytest.raises(TypeError) as error_info:
        foo(Tensor([1]))
    assert "The left and right operands of 'and', 'or' must be consistent with" in str(error_info.value)


def test_cell_or_different_type_variable_tensor():
    """
    Feature: graph and syntax
    Description: Test and syntax in graph mode.
    Expectation: No exception.
    """
    
    class OrOperationNet1(nn.Cell):
        def __init__(self):
            super(OrOperationNet1, self).__init__()

        def construct(self, x, y):
            out = x or y
            return out
    
    x = Tensor([1])
    y = Tensor([1.0])
    net = AndOperationNet1()
    with pytest.raises(TypeError) as error_info:
        net(x, y)
    assert "The left and right operands of 'and', 'or' must be consistent with" in str(error_info.value)


def test_jcell_or_constant_and_variable_tensor_2():
    """
    Feature: graph and syntax
    Description: Test and syntax in graph mode.
    Expectation: No exception.
    """
    class OrOperationNet2(nn.Cell):
        def __init__(self):
            super(OrOperationNet2, self).__init__()

        def construct(self, x, y):
            out = x and Tensor([1.0])
            return out
    
    x = Tensor([1])
    net = OrOperationNet2()
    with pytest.raises(TypeError) as error_info:
        net(x)
    assert "The left and right operands of 'and', 'or' must be consistent with" in str(error_info.value)
