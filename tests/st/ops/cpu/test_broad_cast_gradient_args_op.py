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
import numpy as np
import pytest
from mindspore import Tensor
import mindspore.context as context
import mindspore.nn as nn
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, device_target="CPU")


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.args = P.BroadcastGradientArgs()

    def construct(self, s0, s1):
        return self.args(s0, s1)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_net():
    shape0 = (4, 2, 1)
    shape1 = (2, 7)
    net = Net()
    r0, r1 = net(Tensor(shape0), Tensor(shape1))
    print(r0, r1)
    r0_expected = (2,)
    r1_expected = (0,)

    assert np.array_equal(r0_expected, r0)
    assert np.array_equal(r1_expected, r1)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_net1():
    shape0 = (4, 2, 1)
    shape1 = (9, 1, 2, 7)
    net = Net()
    r0, r1 = net(Tensor(shape0), Tensor(shape1))
    print(r0, r1)
    r0_expected = (0, 3)
    r1_expected = (1,)

    assert np.array_equal(r0_expected, r0)
    assert np.array_equal(r1_expected, r1)
