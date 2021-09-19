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
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore import dtype as mstype

class Net(nn.Cell):
    def __init__(self, out_type):
        super(Net, self).__init__()
        self.upper_bound = P.UpperBound(out_type = out_type)

    def construct(self, x_, y_):
        return self.upper_bound(x_, y_)

def test_upper_bound():
    a = Tensor(np.arange(12).reshape(3, 4).astype(np.int8))
    b = Tensor(np.array([[3], [4], [8]]).astype(np.int8))
    expect = np.array([[4], [1], [1]], np.int32)
    context.set_context(mode = context.GRAPH_MODE, device_target = "CPU")
    LB = Net(mstype.int32)
    output = LB(a, b)
    print(output)
    assert(output.asnumpy() == expect).all()
