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
# ==============================================================================

import numpy as np
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.ops.composite import GradOperation


class RandomPoissonV2(nn.Cell):
    def __init__(self):
        super(RandomPoissonV2, self).__init__()
        self.seed = 5
        self.seed2 = 2
        #mean = Tensor(np.array([1, 2]).astype(np.float32))
        self.randompoissonv2 = P.RandomPoissonV2(self.seed,self.seed2)

    def construct(self, shape,mean):
        return self.randompoissonV2(shape,mean )

def test_randompoissonv2():
    shape = Tensor(np.array([2,2]).astype(np.int32))
    mean = Tensor(np.array([1,2]).astype(np.float32))
    expect = np.array([[[0,2],[0,3]],[[1,3],[3,0]]]).astype(np.float32)
    context.set_context(mode=context.GRAPH_MODE, device_target= "Ascend")
    randompoissonv2 = RandomPoissonV2()
    output = randompoissonv2(shape, mean)
    assert (output.asnumpy() == expect).all()  # 判断算子结果是否符合预期


