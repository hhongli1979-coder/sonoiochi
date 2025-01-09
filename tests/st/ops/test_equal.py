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

import os
import pytest
import numpy as np

from mindspore import Tensor, nn, ops, Tensor, context
from mindspore.common import dtype as mstype


class EqualNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.equal = ops.Equal()

    def construct(self, input_x, input_y):
        out = self.equal(input_x, input_y)
        return out


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.parametrize('dtype', [mstype.float32, mstype.float16])
def test_equal_net(dtype):
    """
    Feature: equal test case
    Description: equal test case
    Expectation: the result is correct
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})

    net = EqualNet()

    in1 = [1, 2, 3, 4, 5, 6, 5, 4, 3, 2]
    in2 = [1, 3, 4, 5, 5, 8, 9, 4, 3, 2]
    out = np.array(in1) == np.array(in2)

    in1 = Tensor(in1, dtype)
    in2 = Tensor(in2, dtype)
    ms_out = net(in1, in2)
    assert ms_out.dtype == mstype.bool_
    assert np.allclose(ms_out.asnumpy(), out, 0.01, 0.01)

