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

import pytest

import mindspore as ms
import mindspore.context as context
import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore.ops import functional as F


class Net(nn.Cell):
    def __init__(self, seed=0, seed2=0):
        super(Net, self).__init__()
        self.seed = seed
        self.seed2 = seed2
        self.stdlaplace = P.StandardLaplace(seed, seed2)

    def construct(self, shape):
        return self.stdlaplace(shape)


class StdNormalContinuousCallNet(nn.Cell):
    def __init__(self, seed=0, seed2=0):
        super(StdNormalContinuousCallNet, self).__init__()
        self.seed = seed
        self.seed2 = seed2
        self.stdlaplace = P.StandardLaplace(seed, seed2)

    def construct(self, shape):
        out1 = self.stdlaplace(shape)
        out2 = self.stdlaplace(shape)
        return out1, out2


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_net(mode):

    context.set_context(mode=mode)

    seed = 10
    seed2 = 10
    shape = (5, 6, 8)
    net = Net(seed, seed2)
    output1 = net(shape)
    assert output1.shape == shape

    output1_1 = net(shape)
    # the results of successive calls should be different
    assert (output1.asnumpy().flatten() != output1_1.asnumpy().flatten()).any()

    seed = 0
    seed2 = 10
    shape = (5, 6, 8)
    net2 = Net(seed, seed2)
    output2 = net2(shape)
    assert output2.shape == shape
    # same seed should generate same random number
    assert (output1.asnumpy().flatten() == output2.asnumpy().flatten()).all()

    seed = 0
    seed2 = 0
    shape = (130, 120, 141)
    net3 = Net(seed, seed2)
    output3 = net3(shape)
    assert output3.shape == shape


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_standard_normal_functional(mode):
    """
    Feature: Functional interface of StandardLaplace operation
    Description: input the shape and random seed, test the output value and shape
    Expectation: the value and shape of output tensor match the predefined values
    """
    context.set_context(mode=mode)

    ms.set_seed(1)
    seed = 10
    shape = (5, 6, 8)
    output1 = F.standard_laplace(shape, seed)
    assert output1.shape == shape

    # the results of successive calls should be different
    output2 = F.standard_laplace(shape, seed)
    assert (output1.asnumpy().flatten() != output2.asnumpy().flatten()).any()

    ms.set_seed(1)
    # the result is the same after resetting the seed
    output3 = F.standard_laplace(shape, seed)
    assert (output1.asnumpy().flatten() == output3.asnumpy().flatten()).all()


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_continuous_call_net(mode):

    context.set_context(mode=mode)

    seed = 10
    seed2 = 10
    shape = (2, 3, 4)
    net = StdNormalContinuousCallNet(seed, seed2)
    output1, output2 = net(shape)
    assert output1.shape == shape
    assert output2.shape == shape

    assert (output1.asnumpy().flatten() != output2.asnumpy().flatten()).any()
