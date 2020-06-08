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

import logging
import numpy as np
import mindspore.context as context
import mindspore.ops.composite as C
from mindspore import Tensor
from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore.nn.composite_ops import ReLU

log = logging.getLogger("ME")
log.setLevel(level=logging.DEBUG)
context.set_context(mode=context.GRAPH_MODE, save_graphs=True, device_target="Ascend")

class Net(Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.relu = ReLU()

    def construct(self, x):
        return self.relu(x)

class Net_grad(Cell):
    def __init__(self):
        super(Net_grad, self).__init__()
        self.relu = ReLU()

    def construct(self, x, dout):
        return C.grad_all_with_sens(self.relu)(x, dout)

class Net1(Cell):
    def __init__(self):
        super(Net1, self).__init__()
        self.relu = P.ReLU()

    def construct(self, x):
        return self.relu(x)

class Net1_grad(Cell):
    def __init__(self):
        super(Net1_grad, self).__init__()
        self.relu_grad = P.ReluGrad()

    def construct(self, dy, x):
        return self.relu_grad(dy, x)

# composite not inline funcGraph
def test_composite_relu():
    x = np.random.normal(0, 1, [1, 3, 1, 3]).astype(np.float32)
    net = Net()
    net1 = Net1()
    result = net(Tensor(x))
    result1 = net1(Tensor(x))
    print("================relu result=======================")
    print("x: {}".format(x))
    print("result: {}".format(result))
    print("result1: {}".format(result1))
    print("=======================================")

def test_composite_relu_grad():
    x = np.random.normal(0, 1, [1, 3, 1, 3]).astype(np.float32)
    dout = np.random.normal(0, 1, [1, 3, 1, 3]).astype(np.float32)
    net = Net_grad()
    net1 = Net1_grad()
    output = net(Tensor(x), Tensor(dout))
    output1 = net1(Tensor(dout), Tensor(x))
    print("================relu_grad result=======================")
    print("input: {}".format(x))
    print("dout: {}".format(dout))
    print("output: {}".format(output))
    print("output1: {}".format(output1))
    print("=======================================")

#test_composite_relu()
test_composite_relu_grad()
