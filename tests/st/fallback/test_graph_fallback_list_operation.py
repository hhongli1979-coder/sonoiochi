# Copyright 2023 Huawei Technologies Co., Ltd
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
""" test graph JIT Fallback list operation """
import pytest

import mindspore as ms
from mindspore import Tensor
from mindspore.common.api import jit
from mindspore import dtype as mstype

ms.set_context(mode=ms.GRAPH_MODE)

list1 = [Tensor([1]), Tensor([2])]


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_global_list_inplace():
    """
    Feature: Support list inplace operation in graph mode.
    Description: Support list inplace operation in graph mode.
    Expectation: No exception.
    """

    @jit
    def foo():
        list1.append(Tensor([2]))
        return list1

    ret = foo()
    assert id(list1) == id(ret)
    assert ret == [Tensor([1]), Tensor([2]), Tensor([2])]


list2 = [Tensor([1]), Tensor([2])]


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_global_list_inplace_2():
    """
    Feature: Support list inplace operation in graph mode.
    Description: Support list inplace operation in graph mode.
    Expectation: No exception.
    """

    @jit
    def foo():
        list2.append(Tensor([3]))
        return len(list2)

    ret = foo()
    assert ret == 3
    assert len(list2) == 3
    assert list2 == [Tensor([1]), Tensor([2]), Tensor([3])]


list3 = [Tensor([1]), Tensor([2])]


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_global_list_inplace_3():
    """
    Feature: Support list inplace operation in graph mode.
    Description: Support list inplace operation in graph mode.
    Expectation: No exception.
    """

    @jit
    def foo():
        list3.append(Tensor([2]))
        return list3[2]

    ret = foo()
    assert ret == Tensor([2])
    assert list3 == [Tensor([1]), Tensor([2]), Tensor([2])]


list4 = [Tensor([1]), Tensor([2])]


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_global_list_inplace_4():
    """
    Feature: Support list inplace operation in graph mode.
    Description: Support list inplace operation in graph mode.
    Expectation: No exception.
    """

    @jit
    def foo():
        list4.append(Tensor([2]))
        return list4[2], list4[0]

    ret = foo()
    assert len(ret) == 2
    assert ret[0] == Tensor([2])
    assert ret[1] == Tensor([1])
    assert list4 == [Tensor([1]), Tensor([2]), Tensor([2])]


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_input_list_inplace():
    """
    Feature: Support list inplace operation in graph mode.
    Description: Support list inplace operation in graph mode.
    Expectation: No exception.
    """

    x = [1, 2]

    @jit
    def foo(m):
        m.append(3)
        return m

    ret = foo(x)
    assert id(x) == id(ret)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_input_list_inplace_2():
    """
    Feature: Support list inplace operation in graph mode.
    Description: Support list inplace operation in graph mode.
    Expectation: No exception.
    """

    x = [Tensor([1], dtype=mstype.float64), Tensor([2], dtype=mstype.float64)]

    @jit
    def foo(m):
        m.append(Tensor([2], dtype=mstype.float64))
        a = Tensor([0], dtype=mstype.float64)
        for i in m:
            a += i
        return a

    ret = foo(x)
    assert ret == Tensor([5], dtype=mstype.float64)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_input_nested_list_inplace():
    """
    Feature: Support list inplace operation in graph mode.
    Description: Support list inplace operation in graph mode.
    Expectation: No exception.
    """

    x = [1, 2, [3, 4], 3]

    @jit
    def foo(m):
        element = m[2]
        element.append(3)
        return element

    ret = foo(x)
    assert ret == [3, 4, 3]
    assert id(ret) == id(x[2])


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_input_nested_list_inplace_2():
    """
    Feature: Support list inplace operation in graph mode.
    Description: Support list inplace operation in graph mode.
    Expectation: No exception.
    """

    x = [1, 2, ([3, 4], 1), 3]

    @jit
    def foo(m):
        element = m[2][0]
        element.append(3)
        return element

    ret = foo(x)
    assert ret == [3, 4, 3]
    assert id(ret) == id(x[2][0])


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_input_nested_list_inplace_3():
    """
    Feature: Support list inplace operation in graph mode.
    Description: Support list inplace operation in graph mode.
    Expectation: No exception.
    """

    x = (1, 2, ([3, 4], 1), 3)

    @jit
    def foo(m):
        element = m[2][0]
        element.append(3)
        return element

    ret = foo(x)
    assert ret == [3, 4, 3]
    assert id(ret) == id(x[2][0])


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_input_list_inplace_with_name_reference():
    """
    Feature: Support list inplace operation in graph mode.
    Description: Support list inplace operation in graph mode.
    Expectation: No exception.
    """
    @jit
    def foo(a, b):
        m = a
        m.append(b)
        return m

    x = [1, 2]
    y = 3
    ret = foo(x, y)
    assert id(ret) == id(x)
    assert x == [1, 2, 3]


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_input_list_inplace_with_name_reference_2():
    """
    Feature: Support list inplace operation in graph mode.
    Description: Support list inplace operation in graph mode.
    Expectation: No exception.
    """
    def inner_append(a, b):
        a.append(b)
        return a

    @jit
    def foo(a, b):
        m = inner_append(a, b)
        m.append(4)
        return m

    x = [1, 2]
    y = 3
    ret = foo(x, y)
    assert id(ret) == id(x)
    assert x == [1, 2, 3, 4]


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_empty_list_append():
    """
    Feature: Support list inplace operation in graph mode.
    Description: Support list inplace operation in graph mode.
    Expectation: No exception.
    """
    @jit
    def foo(m):
        x = []
        for i in m:
            x.append(i)
        return x

    ret = foo(Tensor([1, 2, 3]))
    assert ret == [Tensor(1), Tensor(2), Tensor(3)]
