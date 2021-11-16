# Copyright 2019 Huawei Technologies Co., Ltd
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
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.ops.composite import GradOperation

context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
class Net(nn.Cell):
    def __init__(self, offsets, size):
        super(Net, self).__init__()
        self.slice = P.Slice()
        self.offsets = offsets
        self.size = size

    def construct(self, input):
        return self.slice(input, self.offsets, self.size)


offsets = (1, 0, 0)
size = (1, 1, 3)

def test_net_complex64():
    input_x = np.array([[[1, 1, 1], [2, 2, 3]],
                    [[3, 3, 3], [4, 4, 4]],
                    [[5, 5, 5], [6, 6, 6]]
                   ]).astype(np.complex64)
    net = Net(offsets, size)
    tinput = Tensor(input_x)
    output = net(tinput)
    print(output.asnumpy())
    assert np.all([[[3, 3, 3]]] == output.asnumpy())



