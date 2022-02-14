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

import pytest
import mindspore.nn as nn
from mindspore import Tensor, ms_function, context, Parameter
import mindspore.common.dtype as mstype

context.set_context(mode=context.GRAPH_MODE)


@pytest.mark.skip(reason='Not support print None yet')
def test_print_none():
    class Net(nn.Cell):
        def construct(self, input):
            print("test_none:", input)
            return input

    net = Net()
    input = None
    res = net(input)
    print("res:", res)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_func_none_1():
    class Net(nn.Cell):
        def __init__(self):
            super().__init__()
            self.param = Parameter(Tensor(1, dtype=mstype.int64), name="param")

        def func(self, input):
            if input == self.param:
                self.param = input * 2
            return None

        def construct(self, input):
            if self.func(input) == None:
                self.param = self.param + 2 * input
            else:
                self.param = self.param + 3 * input
            return self.param

    net = Net()
    input = Tensor([1], dtype=mstype.int32)
    res = net(input)
    print("res:", res)
    assert res == 4


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_func_none_2():
    class Net(nn.Cell):
        def __init__(self):
            super().__init__()
            self.param = Parameter(Tensor(1, dtype=mstype.int64), name="param")

        def func(self, input):
            if input == self.param:
                self.param = input * 2
            return None

        def construct(self, input):
            if self.func(input) is None:
                self.param = self.param + 2 * input
            else:
                self.param = self.param + 3 * input
            return self.param

    net = Net()
    input = Tensor([1], dtype=mstype.int32)
    res = net(input)
    print("res:", res)
    assert res == 5


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_return_none():
    class Net(nn.Cell):
        def __init__(self):
            super().__init__()
            self.param = Parameter(Tensor([5], dtype=mstype.int32), name='name_a')

        def update_param(self, weight):
            self.param = 2 * weight
            return None

        def construct(self, weight):
            self.update_param(weight)
            return self.param

    net = Net()
    input = Tensor([2], dtype=mstype.int32)
    res = net(input)
    assert res == 4
