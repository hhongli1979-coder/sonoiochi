# Copyright 2020 Huawei Technologies Co., Ltd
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
""" test_net_infer """
import pytest
import numpy as np

import mindspore.nn as nn
from mindspore import Tensor, context

class Net(nn.Cell):
    """ Net definition """

    def __init__(self):
        super(Net, self).__init__()
        self.conv = nn.Conv2d(3, 64, 3, has_bias=False, weight_init='normal')
        self.bn = nn.BatchNorm2d(64)
        self.fc = nn.Dense(64, 10)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()

    def construct(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = self.flatten(x)
        out = self.fc(x)
        return out


def test_net_infer():
    """ test_net_infer """
    Tensor(np.random.randint(0, 255, [1, 3, 224, 224]))
    Net()

context.set_context(mode=context.GRAPH_MODE)
def test_while_endless():
    """ test_while_endless """
    class Net1(nn.Cell):
        def __init__(self, loop_counter):
            super().__init__()
            self.loop_counter = loop_counter

        def construct(self, x):
            num = self.loop_counter
            while num > 0:
                if num == 2:
                    continue
            x = x * x
            return x

    net = Net1(2)
    with pytest.raises(RuntimeError):
        net(5)

def test_while_normal():
    """ test_while_normal """
    class Net1(nn.Cell):
        def __init__(self, loop_counter):
            super().__init__()
            self.loop_counter = loop_counter

        def construct(self, x):
            num = self.loop_counter
            while num > 0:
                if num == 2:
                    num = num - 1
                    continue
                num = num - 1
            return x

    net = Net1(2)
    assert net(5) == 5
