# Copyright 2024 Huawei Technologies Co., Ltd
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

import random
import os
import numpy as np
import pytest
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor, context
import mindspore.common.dtype as mstype

class SubNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.sub = ops.Sub()

    def construct(self, input_x, input_y):
        out = self.sub(input_x, input_y)
        return out

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
def test_sub_scalar():
    """
    Feature: test_sub_scalar test case
    Description: test_sub_scalar test case
    Expectation: the result is correct
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})
    net = SubNet()

    np_in = np.array([1,2,3,4,5,6]).astype(np.int32)

    output_np = np_in - 1
    output_ms = net(Tensor(np_in), 1)
    assert np.allclose(output_ms.asnumpy(), output_np, 0.01, 0.01)

    output_np = 10 - np_in 
    output_ms = net(10, Tensor(np_in))
    assert np.allclose(output_ms.asnumpy(), output_np, 0.01, 0.01)
