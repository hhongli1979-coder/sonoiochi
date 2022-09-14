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
import numpy as np

import mindspore
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops.operations.math_ops import Lu


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.lu = Lu()

    def construct(self, tensor):
        return self.lu(tensor)


def test_01():
    x = torch.tensor([[[1.,1.],[1.,1.]],[[1.,2.],[3.,4.]]])
    net =Net()
    output1, output2 = Lu(x)
    bl1 = torch.tensor([[[1.0000, 1.0000], [1.0000, 0.0000]], [[3.0000, 4.0000],[0.3333, 0.6667]]])
    bl2 = torch.tensor([[1, 2],[2, 2]])
    assert np.all(output1==bl1)
    assert np.all(output2==bl2)



  
   
