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
import numpy as np
import mindspore
from mindspore import context
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore import nn


class RandomPoissonTEST(nn.Cell):
    def __init__(self, seed, seed2):
        super(RandomPoissonTEST, self).__init__()
        self.poisson = P.Poisson(seed, seed2)

    def construct(self, shape, mean):
        return self.poisson(shape, mean)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_poisson_op_case1():
    """
    Feature: Poisson gpu kernel
    Description: test the gamma beta is a tensor.
    Expectation: match to tensorflow benchmark.
    """

    shape = (4, 1)
    mean = Tensor(np.array([5.0, 10.0]), mindspore.float32)
    poisson_test = RandomPoissonTEST(seed=10, seed2=20)
    expect = np.array([4, 2])

    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    output = poisson_test(shape, mean)
    assert (output.shape == expect).all()

    context.set_context(mode=context.PYNATIVE_MODE)
    output = poisson_test(shape, mean)
    assert (output.shape == expect).all()



@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_poisson_op_case2():
    """
    Feature: Poisson gpu kernel
    Description: test the gamma beta is a tensor.
    Expectation: match to tensorflow benchmark.
    """

    shape = (3, 1, 2)
    mean = Tensor(np.array([[3, 4], [5, 6]]), mindspore.float32)
    poisson_test = RandomPoissonTEST(seed=10, seed2=20)
    expect = np.array([3, 2, 2])

    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    output = poisson_test(shape, mean)
    assert (output.shape == expect).all()

    context.set_context(mode=context.PYNATIVE_MODE)
    output = poisson_test(shape, mean)
    assert (output.shape == expect).all()
