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
import numpy as np
import mindspore.nn as nn
import mindspore.common.dtype as mstype
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.ops.operations._inner_ops import FusedOverflow
from mindspore.common.parameter import Parameter

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.fused_overflow = FusedOverflow()

    def construct(self, grad):
        return self.fused_overflow(grad)


def test_net():
    """
    Feature: FusedOverflow
    Description: normal inputs
    Expectation: the result meets the expectation
    """

    gradient = Tensor(np.array([0.22948648, 0.14569908, 0.92861906, np.nan])
                      .reshape([2, 1, 2]).astype(np.float16))
    gradient1 = Tensor(np.array([0.22948648, 0.14569908, 0.92861906, 0.21])
                      .reshape([2, 1, 2]).astype(np.float16))
    net = Net()
    output = net(gradient)
    print(output)
    print(output.shape)
    print(output.type)

    expect_var = np.array([1]).astype(np.int64)
    assert np.allclose(output.asnumpy(), expect_var)

    output1 = net(gradient1)
    expect_var = np.array([0]).astype(np.int64)
    assert np.allclose(output1.asnumpy(), expect_var)

def test_fused_overflow_dynamic():
    """
    Feature: FusedOverflow
    Description: dynamic inputs
    Expectation: the result meets the expectation
    """

    class DynamicNet(nn.Cell):
        def __init__(self):
            super(DynamicNet, self).__init__()
            self.unique = P.Unique()
            self.gather = P.Gather()

            self.fused_overflow = FusedOverflow()

        def construct(self, grad):
            grad_dy, _ = self.unique(grad)
            out = self.fused_overflow(grad_dy)
            return out

    net = DynamicNet()
    gradient = Tensor(np.array([0.22948648, 0.14569908, 0.92861906, np.nan]), mstype.float32)

    output = net(gradient)
    print(output)
    print(output.shape)
    expect_var = np.array([1]).astype(np.int64)
    assert np.allclose(output.asnumpy(), expect_var)
