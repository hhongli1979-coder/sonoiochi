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
""" test graph fallback """
import pytest
from mindspore import Tensor, context, Parameter
import mindspore as ms
import mindspore.nn as nn


context.set_context(mode=context.GRAPH_MODE)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_fallback_tensor_init():
    """
    Feature: Fallback feature
    Description: Test Tensor() in __init__ in graph mode.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.index = Tensor(3, ms.int32)

        def construct(self, input_x):
            while self.index > input_x:
                self.index -= 1
            return self.index

    x = Tensor(0, ms.int32)
    net = Net()
    res = net(x)
    assert res == 0


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_fallback_ms_tensor_init():
    """
    Feature: Fallback feature
    Description: Test ms.Tensor() in __init__ in graph mode.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.index = ms.Tensor(0, ms.int32)

        def construct(self, input_x):
            while self.index < input_x:
                self.index += 1
            return self.index

    x = ms.Tensor(3, ms.int32)
    net = Net()
    res = net(x)
    assert res == 3


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_fallback_ms_tensor_init_parameter():
    """
    Feature: Fallback feature
    Description:  Test ms.Tensor() in __init__ in graph mode.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.index = Parameter(ms.Tensor(0, ms.int32))

        def construct(self, input_x):
            while self.index < input_x:
                self.index += 2
            return self.index + 2

    x = ms.Tensor(4, ms.int32)
    net = Net()
    res = net(x)
    assert res == 6
