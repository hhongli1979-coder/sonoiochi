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
from mindspore import context, nn, Tensor
from mindspore import dtype as mstype
from mindspore.ops import composite as C

context.set_context(mode=context.GRAPH_MODE)

def add(x, y):
    return x + y

class ReduceNetWithoutInit(nn.Cell):
    def __init__(self, fg):
        super(ReduceNetWithoutInit, self).__init__()
        self.reduce = C.reduce
        self.fg = fg

    def construct(self, nest_tensor_list):
        output = self.reduce(self.fg, nest_tensor_list)
        return output

class ReduceNetWithInit(nn.Cell):
    def __init__(self, fg):
        super(ReduceNetWithInit, self).__init__()
        self.reduce = C.reduce
        self.fg = fg

    def construct(self, nest_tensor_list, init_value):
        output = self.reduce(self.fg, nest_tensor_list, init_value)
        return output

@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_reduce_with_tuple_tensor_input():
    """
    Feature: Reduce
    Description: Test whether the Reduce with single tensor input can run successfully.
    Expectation: success.
    """
    x = (Tensor(np.array([1, 2, 3]), mstype.float32), Tensor(np.array([4, 5, 6]), mstype.float32))
    common_reduce_without_init = ReduceNetWithoutInit(add)
    output_x = common_reduce_without_init(x)
    expect_output_x = np.array([5.0, 7.0, 9.0])
    assert isinstance(output_x, Tensor)
    assert np.allclose(output_x.asnumpy(), expect_output_x)

    y = (Tensor(np.array([1, 2, 3]), mstype.float32), Tensor(np.array([4, 5, 6]), mstype.float32))
    init_value = Tensor(np.array([7, 8, 9]), mstype.float32)
    common_reduce_with_init = ReduceNetWithInit(add)
    output_y = common_reduce_with_init(y, init_value)
    expect_output_y = np.array([12.0, 15.0, 18.0])
    assert isinstance(output_y, Tensor)
    assert np.allclose(output_y.asnumpy(), expect_output_y)

    x_one_element = (Tensor(np.array([1]), mstype.float32),)
    common_reduce_without_init = ReduceNetWithoutInit(add)
    output_x_one_element = common_reduce_without_init(x_one_element)
    expect_output_x_one_element = np.array([1.0])
    assert isinstance(output_x_one_element, Tensor)
    assert np.allclose(output_x_one_element.asnumpy(), expect_output_x_one_element)

    x_none_element = ()
    init_value_one_element = Tensor(np.array([7]), mstype.float32)
    common_reduce_with_init = ReduceNetWithInit(add)
    output_x_none_element = common_reduce_with_init(x_none_element, init_value_one_element)
    expect_output_x_none_element = np.array([7.0])
    assert isinstance(output_x_none_element, Tensor)
    assert np.allclose(output_x_none_element.asnumpy(), expect_output_x_none_element)

@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_reduce_with_list_tensor_input():
    """
    Feature: Reduce
    Description: Test whether the Reduce with single tensor input can run successfully.
    Expectation: success.
    """
    x = [Tensor(np.array([1, 2, 3]), mstype.float32), Tensor(np.array([4, 5, 6]), mstype.float32)]
    common_reduce_without_init = ReduceNetWithoutInit(add)
    output_x = common_reduce_without_init(x)
    expect_output_x = np.array([5.0, 7.0, 9.0])
    assert isinstance(output_x, Tensor)
    assert np.allclose(output_x.asnumpy(), expect_output_x)

    y = [Tensor(np.array([1, 2, 3]), mstype.float32), Tensor(np.array([4, 5, 6]), mstype.float32)]
    init_value = Tensor(np.array([7, 8, 9]), mstype.float32)
    common_reduce_with_init = ReduceNetWithInit(add)
    output_y = common_reduce_with_init(y, init_value)
    expect_output_y = np.array([12.0, 15.0, 18.0])
    assert isinstance(output_y, Tensor)
    assert np.allclose(output_y.asnumpy(), expect_output_y)

    x_one_element = [Tensor(np.array([1]), mstype.float32)]
    common_reduce_without_init = ReduceNetWithoutInit(add)
    output_x_one_element = common_reduce_without_init(x_one_element)
    expect_output_x_one_element = np.array([1.0])
    assert isinstance(output_x_one_element, Tensor)
    assert np.allclose(output_x_one_element.asnumpy(), expect_output_x_one_element)

    x_none_element = []
    init_value_one_element = Tensor(np.array([7]), mstype.float32)
    common_reduce_with_init = ReduceNetWithInit(add)
    output_x_none_element = common_reduce_with_init(x_none_element, init_value_one_element)
    expect_output_x_none_element = np.array([7.0])
    assert isinstance(output_x_none_element, Tensor)
    assert np.allclose(output_x_none_element.asnumpy(), expect_output_x_none_element)

@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_reduce_with_dict_tensor_input():
    """
    Feature: Reduce
    Description: Test whether the Reduce with single tensor input can run successfully.
    Expectation: success.
    """
    x = {Tensor(np.array([1, 2, 3]), mstype.float32): 'a', Tensor(np.array([4, 5, 6]), mstype.float32): 'b'}
    common_reduce_without_init = ReduceNetWithoutInit(add)
    output_x = common_reduce_without_init(x)
    expect_output_x = np.array([5.0, 7.0, 9.0])
    assert isinstance(output_x, Tensor)
    assert np.allclose(output_x.asnumpy(), expect_output_x)

    y = {Tensor(np.array([1, 2, 3]), mstype.float32): 'a', Tensor(np.array([4, 5, 6]), mstype.float32): 'b'}
    init_value = Tensor(np.array([7, 8, 9]), mstype.float32)
    common_reduce_with_init = ReduceNetWithInit(add)
    output_y = common_reduce_with_init(y, init_value)
    expect_output_y = np.array([12.0, 15.0, 18.0])
    assert isinstance(output_y, Tensor)
    assert np.allclose(output_y.asnumpy(), expect_output_y)

    x_one_element = {Tensor(np.array([1, 2, 3]), mstype.float32): 'a'}
    common_reduce_without_init = ReduceNetWithoutInit(add)
    output_x_one_element = common_reduce_without_init(x_one_element)
    expect_output_x_one_element = np.array([1.0, 2.0, 3.0])
    assert isinstance(output_x_one_element, Tensor)
    assert np.allclose(output_x_one_element.asnumpy(), expect_output_x_one_element)

    x_one_element = {}
    init_value_one_element = Tensor(np.array([7]), mstype.float32)
    common_reduce_with_init = ReduceNetWithInit(add)
    output_x_none_element = common_reduce_with_init(x_one_element, init_value_one_element)
    expect_output_x_none_element = np.array([7.0])
    assert isinstance(output_x_none_element, Tensor)
    assert np.allclose(output_x_none_element.asnumpy(), expect_output_x_none_element)

@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_reduce_without_iterative_input():
    """
    Feature: Reduce
    Description: When the inputs to reduce have no iterative input, the reduce function should raise an error.
    Expectation: error.
    """
    x = 'a'
    common_reduce_without_init = ReduceNetWithoutInit(add)
    with pytest.raises(Exception, match=r".*reduce\(\) arg 2 must support iteration.*"):
        common_reduce_without_init(x)

@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_reduce_with_empty_input_without_init_value():
    """
    Feature: Reduce
    Description: When the inputs to reduce have no iterative input, the reduce function should raise an error.
    Expectation: error.
    """
    y = ()
    common_reduce_without_init = ReduceNetWithoutInit(add)
    with pytest.raises(Exception, match=r".*reduce\(\) of empty sequence with no initial value.*"):
        common_reduce_without_init(y)

@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_reduce_with_args_less_than_two():
    """
    Feature: Reduce
    Description: When the inputs to reduce have no iterative input, the reduce function should raise an error.
    Expectation: error.
    """
    @ms.jit
    def reduce_op_one_arg():
        return C.reduce(1)

    with pytest.raises(Exception, match=".*reduce expects at least 2 arguments, but got 1*"):
        reduce_op_one_arg()

@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_reduce_with_args_more_than_three():
    """
    Feature: Reduce
    Description: When the inputs to reduce have no iterative input, the reduce function should raise an error.
    Expectation: error.
    """
    @ms.jit
    def reduce_op_four_arg():
        return C.reduce(1, 2, 3, 4)

    with pytest.raises(Exception, match=".*reduce expects at most 3 arguments, but got 4*"):
        reduce_op_four_arg()
