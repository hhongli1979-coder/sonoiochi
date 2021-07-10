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

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.ops import GradOperation

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")


class Net(nn.Cell):
    def __init__(self, shift, axis):
        super(Net, self).__init__()
        self.roll = nn.Roll(shift, axis)

    def construct(self, x):
    	return self.roll(x)

class Grad(nn.Cell):
    def __init__(self, net, grad):
        super(Grad, self).__init__()
        self.net = net
        self.grad_roll_output = grad
        self.grad_op = GradOperation(get_all=True, sens_param=True)

    def construct(self, x):
        gradient_function = self.grad_op(self.net)
        return gradient_function(x, self.grad_roll_output)

def test_grad():
    arr_x = np.array([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]).astype(np.float32)
    arr_grad = np.array([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]).astype(np.float32)
    shift = [1, -2]
    axis = [0, 1]
    roll_grad = Grad(Net(shift, axis), Tensor(arr_grad))
    grad_output = roll_grad(Tensor(arr_x))
    print(grad_output)


def test_net():
    arr_x = np.array([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]).astype(np.float32)
    shift = [1, -2]
    axis = [0, 1]
    roll = Net(shift, axis)
    output = roll(Tensor(arr_x))
    print("====input========")
    print(arr_x)
    print("====output=======")
    print(output)

