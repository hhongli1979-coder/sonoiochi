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
""" test_list_append """
import pytest
import numpy as np
import mindspore.common.dtype as mstype
from mindspore import Tensor, ms_function, context


context.set_context(mode=context.GRAPH_MODE)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_list_append_1():
    """
    Feature: List append
    Description: support list append.
    Expectation: No exception.
    """
    @ms_function
    def list_append(y):
        x = [1, 2, 3]
        x.append(y)
        x.append(5)
        return x
    input_y = Tensor(4, mstype.int32)
    res = list_append(input_y)
    assert np.all(res == (1, 2, 3, Tensor(4, mstype.int32), 5))


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_list_append_2():
    """
    Feature: List append
    Description: support list append.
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
def test_list_append_3():
    """
    Feature: List append
    Description: support list append.
    Expectation: No exception.
    """
    @ms_function
    def list_append(x, y):
        x.append(y)
        x.append(5)
        return x
    list_x = []
    value = Tensor(4, mstype.int32)
    res = list_append(list_x, value)
    assert np.all(res == (Tensor(4, mstype.int32), 5))
