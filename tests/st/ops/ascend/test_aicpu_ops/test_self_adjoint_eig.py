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

from tkinter import X
import numpy as np
import mindspore.common.dtype as mstype
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

class Net(nn.Cell):
    def __init__(self):
      super(Net, self).__init__()
      self.self_adjoint_eig = P.SelfAdjointEig()
      
    
    def construct(self,tensor):
        return self.self_adjoint_eig(tensor)

def test_net_float32():
    x = np.random.randn(3,2,2).astype(np.float32)
    net = Net()
    output = net(Tensor(x))
    print(output)

def test_net_double64():
    x = np.random.randn(3,2,2).astype(np.double62)
    net = Net()
    output = net(Tensor(x))
    print(output)

def test_net_complex64():
    x = np.random.randn(3,2,2).astype(np.complex64)
    net = Net()
    output = net(Tensor(x))
    print(output)

def test_net_complex128():
    x = np.random.randn(3,2,2).astype(np.complex128)
    net = Net()
    output = net(Tensor(x))
    print(output)