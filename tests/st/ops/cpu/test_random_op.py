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

import pytest
import numpy as np
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.ops.composite as C
from mindspore.common.api import ms_function
from mindspore.common.initializer import initializer
from mindspore.common.parameter import Parameter
from mindspore.common import dtype as mstype
import mindspore.nn as nn
import mindspore.context as context

context.set_context(device_target='CPU')


class StandardNormal(nn.Cell):
    def __init__(self, shape, seed=1, mean=0,std=1.0):
        super(StandardNormal, self).__init__()
        self.StandardNormal = P.StandardNormal()
        self.mean = mean
        self.std = std
        self.shape = shape
        self.seed = seed
        #C.normal(shape=self.shape,mean=self.mean, stddev=self.std, seed=self.seed)

    @ms_function
    def construct(self):
        return  self.StandardNormal(shape=self.shape,mean=self.mean, stddev=self.std,  seed=self.seed)


@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_random():
    mean = Tensor(1.0, mstype.float32)
    std = Tensor(1.0, mstype.float32)
    net = StandardNormal(shape = (4,4),mean=mean, std = std)
    print(net)

if __name__=="__main__":
    test_random()
