# Copyright 2023 Huawei Technologies Co., Ltd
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
from mindspore.ops.operations import _inner_ops as P
from mindspore import Tensor

class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.use_first_moment = False
        self.apply_came_part4 = P.ApplyCamePart4()

    def construct(self, *inputs):
        return self.apply_came_part4(*inputs)

def test_net():
    apply_came_part4 = Net()
    param = Tensor(np.ones([1024, 64]), dtype=ms.float32)
    m = Tensor(np.ones([1024, 64]), dtype=ms.float32)
    r = Tensor(np.ones([1024]), dtype=ms.float32)
    c = Tensor(np.ones([64]), dtype=ms.float32)
    weight_decay = 0.8
    lr = 0.5
    beta3 = 0.5
    sum_r = Tensor(np.array([128.]), dtype=ms.float32)
    sum_u_r = Tensor(np.ones([1024]), dtype=ms.float32)
    sum_u_c = Tensor(np.ones([64]), dtype=ms.float32)
    sum_u_rc = Tensor(np.array([128.]), dtype=ms.float32)
    global_shape = (1024, 64)
    input = [param, m, r, c, weight_decay, lr, beta3, sum_r, sum_u_r, sum_u_c, sum_u_rc, global_shape]
    output = apply_came_part4(*input)
    print(output[0].float().asnumpy())
