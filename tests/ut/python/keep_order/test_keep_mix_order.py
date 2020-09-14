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
import numpy as np

import mindspore as ms
import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops.functional as F
from mindspore import Parameter
from mindspore.common.initializer import initializer
from mindspore.common.tensor import Tensor
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, save_graphs=False)


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.Assign = P.Assign()
        self.Add = P.TensorAdd()
        self.Sub = P.Sub()
        self.alloc_status = P.NPUAllocFloatStatus()
        self.get_status = P.NPUGetFloatStatus()
        self.clear_status = P.NPUClearFloatStatus()
        self.weight = Parameter(initializer(1, [1], ms.int32), name="w")

    def construct(self, x, y):
        init = self.alloc_status()
        out = self.Assign(self.weight, x)
        out1 = self.Add(out, self.weight)
        flag = self.get_status(init)
        out2 = self.Sub(y, self.weight)
        out3 = self.Assign(self.weight, out2)
        out4 = self.Add(out1, out3)
        clear = self.clear_status(flag)
        out4 = F.depend(out4, clear)
        return out4


def test_mix_order():
    context.set_context(mode=context.GRAPH_MODE)
    net = Net()
    net.add_flags(has_effect=True)
    x = Tensor(np.ones([1]).astype(np.int32) * 100)

    print("MyPrintResult dataX:", x)
    result = net(x, x)
    print("MyPrintResult data::", result)
