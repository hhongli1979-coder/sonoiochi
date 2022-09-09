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
import pytest
import torch
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.common.initializer import initializer
from mindspore.common.parameter import Parameter
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, device_target='CPU')


class GLU(nn.Cell):
    def __init__(self, axis=-1):
        super(GLU, self).__init__()
        self.glu = P.GLU(axis)
      
    def construct(self, x):
        return self.glu(x)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_glu():
    input_data = np.random.uniform(
        low=-1, high=1, size=(4, 4)).astype(np.float32)
    glu = GLU()
    output = glu(Tensor(input_data))
    expect = torch.nn.functional.glu(Tensor(input_data), -1)
    print(output)
    assert (output.asnumpy() == expect).all()
