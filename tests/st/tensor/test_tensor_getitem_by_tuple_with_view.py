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
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, nn


class Net(nn.Cell):
    def construct(self, x):
        return x[0, ..., True]


class Net2(nn.Cell):
    def construct(self, x):
        return x[True, True]


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_getitem_by_tuple_normal_index(mode):
    """
    Feature: tensor getitem by tuple with view
    Description: Verify the result
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor(np.arange(12).reshape((2, 2, 3)), ms.float32)
    net = Net()
    output = net(x)
    expect_output = np.array([[[0], [1], [2]], [[3], [4], [5]]], dtype=np.float32)
    assert np.array_equal(output.asnumpy(), expect_output)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_getitem_by_tuple_double_bool(mode):
    """
    Feature: tensor getitem by tuple with view (double bool)
    Description: Verify the result
    Expectation: success, only the first bool will work
    """
    ms.set_context(mode=mode)
    x = Tensor(np.arange(12).reshape((2, 2, 3)), ms.float32)
    net = Net2()
    output = net(x)
    expect_output = np.array([[[[0, 1, 2], [3, 4, 5]], [[6, 7, 8], [9, 10, 11]]]], dtype=np.float32)
    assert np.array_equal(output.asnumpy(), expect_output)
