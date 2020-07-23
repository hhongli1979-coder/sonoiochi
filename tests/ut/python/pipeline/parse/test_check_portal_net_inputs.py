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
""" test check portal net inputs"""
import numpy as np

import mindspore.nn as nn
from mindspore import Tensor
from mindspore import context

context.set_context(mode=context.GRAPH_MODE)


def test_check_portal_net_inputs():
    class InnerNet(nn.Cell):
        def __init__(self):
            super(InnerNet, self).__init__()

        def construct(self, x, y, z):
            return x, y, z

    class PortalNet(nn.Cell):
        def __init__(self, net):
            super(PortalNet, self).__init__()
            self.net = net

        def construct(self, x, y, z):
            return self.net(x, y, 1)

    x = Tensor(np.arange(3 * 4 * 5).reshape((3, 4, 5)))
    net1 = InnerNet()
    net_test = PortalNet(net=net1)
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=True)
    net_test(x, x, x)
