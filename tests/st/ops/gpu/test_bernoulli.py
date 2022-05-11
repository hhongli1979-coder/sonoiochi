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
import numpy as np
import pytest

import mindspore.nn as nn
from mindspore import Tensor
import mindspore.context as context
from mindspore.ops import operations as P
from mindspore.ops.operations import _inner_ops as inner


class Net(nn.Cell):
    def __init__(self, seed=-1):
        super(Net, self).__init__()
        self.bernoulli = P.Bernoulli(seed)

    def construct(self, x_, p_):
        return self.bernoulli(x_, p_)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli():
    """
    Feature: bernoulli function
    Description: test cases for Bernoulli
    Expectation: the result matches scipy
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    x_shape = [32, 16, 2, 5]
    x = np.ones(x_shape).astype(np.float32)
    bernoulli = Net()
    tx = Tensor(x)
    output = bernoulli(tx, tx)
    # check output
    output_np = output.asnumpy()
    nonzero_count = np.count_nonzero(output_np)
    output_sum = np.sum(output_np)
    assert nonzero_count == output_sum


class BernoulliDynamic(nn.Cell):
    def __init__(self, seed=-1):
        super(BernoulliDynamic, self).__init__()
        self.test_dynamic = inner.GpuConvertToDynamicShape()
        self.bernoulli = P.Bernoulli(seed)

    def construct(self, x, p):
        x = self.test_dynamic(x)
        p = self.test_dynamic(p)
        return self.bernoulli(x, p)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic():
    """
    Feature: bernoulli function
    Description: test cases for Bernoulli
    Expectation: the result matches scipy
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    x_1 = np.ones([32, 16, 2, 5]).astype(np.float32)
    x_2 = np.ones([32, 16, 2, 5, 6]).astype(np.float32)
    net = BernoulliDynamic()

    output_1 = net(Tensor(x_1), Tensor(x_1))
    nonzero_count_1 = np.count_nonzero(output_1.asnumpy())
    x_sum_1 = np.sum(x_1)
    assert nonzero_count_1 == x_sum_1

    output_2 = net(Tensor(x_2), Tensor(x_2))
    nonzero_count_2 = np.count_nonzero(output_2.asnumpy())
    x_sum_2 = np.sum(x_2)
    assert nonzero_count_2 == x_sum_2
