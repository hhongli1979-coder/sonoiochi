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

import pytest
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.nn as nn
import numpy as np
import mindspore.context as context
from mindspore.common.api import ms_function
from mindspore.common import dtype as mstype
from mindspore.common.initializer import initializer
from mindspore.common.parameter import Parameter
context.set_context(device_target="CPU")
class NetReduceMean(nn.Cell):
    def __init__( self):
        super(NetReduceMean, self).__init__()
        self.axis1=1
        self.axis0=0
        self.axis2=-1
        self.reduce_mean = P.ReduceMean(False)
    @ms_function
    def construct(self, indice0, indice1, indice2):
        return (self.reduce_mean(indice0,self.axis0),
                self.reduce_mean(indice1,self.axis1),
                self.reduce_mean(indice2,self.axis2))

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_reduce_mean():
    reduce_mean = NetReduceMean()
    indice0 = Tensor(np.array([
        [[0., 2., 1., 4., 0., 2.],[3., 1., 2., 2., 4., 0.]],
        [[2., 0., 1., 5., 0., 1.],[1., 0., 0., 4., 4., 3.]],
        [[4., 1., 4., 0., 0., 0.],[2., 5., 1., 0., 1., 3.]]
    ]).astype(np.float32))
    indice1 = Tensor(np.array([
        [[0., 2., 1., 4., 0., 2.],[3., 1., 2., 2., 4., 0.]],
        [[2., 0., 1., 5., 0., 1.],[1., 0., 0., 4., 4., 3.]],
        [[4., 1., 4., 0., 0., 0.],[2., 5., 1., 0., 1., 3.]]
    ]).astype(np.float32))
    indice2 = Tensor(np.array([
        [[0., 2., 1., 4., 0., 2.],[3., 1., 2., 2., 4., 0.]],
        [[2., 0., 1., 5., 0., 1.],[1., 0., 0., 4., 4., 3.]],
        [[4., 1., 4., 0., 0., 0.],[2., 5., 1., 0., 1., 3.]]
    ]).astype(np.float32))
    output = reduce_mean(indice0,indice1,indice2)
    print(output[0])
    print(output[1])
    print(output[2])
    expect_0 = np.array([[2., 1., 2., 3., 0., 1], [2., 2., 1., 2., 3., 2.]]).astype(np.float32)
    expect_1 = np.array([[1.5, 1.5, 1.5, 3., 2., 1.],[1.5, 0., 0.5, 4.5, 2., 2.],[3., 3., 2.5, 0., 0.5, 1.5]]).astype(np.float32)
    expect_2 = np.array([[1.5, 2.],[1.5, 2.],[1.5, 2.]]).astype(np.float32)
    assert (output[0].asnumpy() == expect_0).all()
    assert (output[1].asnumpy() == expect_1).all()
    assert (output[2].asnumpy() == expect_2).all()
test_reduce_mean()