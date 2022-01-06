# Copyright 2021 Huawei Technologies Co., Ltd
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
""" test graph fallback """
import pytest
import numpy as np
from mindspore import Tensor, ms_function, context
import mindspore.common.dtype as mstype

context.set_context(mode=context.GRAPH_MODE)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_np_tensor_list():
    """
    Feature: Fallback feature
    Description: support Basic method of Tensor list.
    Expectation: No exception.
    """
    @ms_function
    def np_tensor_list():
        a = Tensor(np.array(4), mstype.int32)
        b = Tensor(np.array(5), mstype.int32)
        c = Tensor(np.array(6), mstype.int32)
        tensor_list = [a, b]
        for tensor in tensor_list:
            print(tensor)
        tensor_list.append(tensor_list[-1] + c)
        return tensor_list

    tensor_list = np_tensor_list()
    print("tensor_list:", tensor_list)
    assert len(tensor_list) == 3


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_list_count():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_count():
        x = list([1, 2, 3])
        res = x.count(1)
        return res
    assert list_count() == 1


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_list_append():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_append():
        x = list([1, 2, 3])
        x.append(4)
        return Tensor(x)
    assert np.all(list_append().asnumpy() == np.array([1, 2, 3, 4]))


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_list_insert_1():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_insert():
        x = list([1, 3, 4])
        x.insert(0, 2)
        return Tensor(x)
    assert np.all(list_insert().asnumpy() == np.array([2, 1, 3, 4]))


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_list_insert_2():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_insert():
        x = list([1, 3, 4])
        x.insert(5, 2)
        return Tensor(x)
    assert np.all(list_insert().asnumpy() == np.array([1, 3, 4, 2]))


@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_list_insert_3():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_insert():
        x = list([1, 3, 4])
        x.insert(-1, 2)
        return Tensor(x)
    assert np.all(list_insert().asnumpy() == np.array([1, 3, 2, 4]))


@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_list_insert_4():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_insert():
        x = list([1, 3, 4])
        x.insert(-5, 2)
        return Tensor(x)
    assert np.all(list_insert().asnumpy() == np.array([2, 1, 3, 4]))


@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_list_remove():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_remove():
        x = list([1, 3, 4])
        x.remove(3)
        return Tensor(x)
    assert np.all(list_remove().asnumpy() == np.array([1, 4]))


@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
def test_list_remove_assign():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_remove():
        x = list([1, 3, 4])
        x.remove(3)
        y = list([1, 2, 3])
        x = y
        return Tensor(x)
    assert np.all(list_remove().asnumpy() == np.array([1, 2, 3]))


@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
def test_list_remove_assign_2():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_remove():
        x = list([1, 3, 4])
        x.remove(3)
        y = list([1, 2, 3])
        z = list([4, 5, 6])
        x = y + z
        x.remove(3)
        return Tensor(x)
    assert np.all(list_remove().asnumpy() == np.array([1, 2, 4, 5, 6]))


@pytest.mark.skip(reason='Not support graph fallback feature yet')
def test_list_remove_assign_3():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_remove():
        x = list([1, 3, 4])
        x.remove(3)
        y = list([1, 2, 3])
        z = list([4, 5, 6])
        x = y + z
        x.remove(3)
        x = z
        return Tensor(x)
    assert np.all(list_remove().asnumpy() == np.array([4, 5, 6]))


@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_list_remove_assign_4():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_remove():
        x = list([1, 3, 4])
        x.remove(3)
        y = list([1, 2, 3])
        x = x + y
        return Tensor(x)
    assert np.all(list_remove().asnumpy() == np.array([1, 4, 1, 2, 3]))


@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_list_reverse():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_reverse():
        x = list([1, 2, 3, 4])
        x.reverse()
        return Tensor(x)
    assert np.all(list_reverse().asnumpy() == np.array([4, 3, 2, 1]))


@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_list_sort():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_sort():
        x = list([1, 2, 6, 5, 0, 3, 4])
        x.sort()
        return Tensor(x)
    assert np.all(list_sort().asnumpy() == np.array([0, 1, 2, 3, 4, 5, 6]))


@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_list_pop():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_sort():
        x = list([1, 2, 6, 5, 0, 3, 4])
        list_pop = x.pop(1)
        return Tensor(list_pop)
    assert np.all(list_sort().asnumpy() == np.array(2))


@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_list_extend():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_extend():
        x = list([1, 2, 3])
        y = list([4, 5, 6])
        x.extend(y)
        return Tensor(x)
    assert np.all(list_extend().asnumpy() == np.array([1, 2, 3, 4, 5, 6]))


@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_list_clear():
    """
    Feature: Fallback feature
    Description: support attr/method of builtin type.
    Expectation: No exception.
    """
    @ms_function
    def list_clear():
        x = list([1, 2, 3])
        x.clear()
        return Tensor(x)
    assert np.all(list_clear().asnumpy() == np.array([]))
