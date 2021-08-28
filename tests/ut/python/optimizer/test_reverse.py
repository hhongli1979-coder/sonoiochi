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
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.context as context

from mindspore import Tensor
from mindspore import dtype as mstype
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, save_graphs=True)

def test_reverse():
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.asinh = P.Asinh()
            self.asinh.invertible_diff(True)
            self.sqrt = P.Sqrt()

        def construct(self, x):
            return self.sqrt(self.asinh(x))

    class GradNet(nn.Cell):
        def __init__(self, net):
            super(GradNet, self).__init__()
            self.net = net
            self.grad_op = ops.GradOperation()
        def construct(self, x):
            gradient_function = self.grad_op(self.net)
            return gradient_function(x)

    x = Tensor(np.array([1.0, 2.0, 5.0]), dtype=mstype.float32)
    net = Net()
    grad = GradNet(net)
    grad(x)
