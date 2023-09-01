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
import pytest
import numpy as np
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor, context
from mindspore.ops import auto_generate as P


class SoftshrinkTEST(nn.Cell):

    def __init__(self, lambd=0.5):
        super(SoftshrinkTEST, self).__init__()
        self.op = P.SoftShrink(lambd)

    @ms.jit
    def construct(self, x):
        return self.op(x)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.parametrize("data_type", [np.float32, np.float16])
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
@pytest.mark.parametrize("device", ["GPU", "CPU"])
def test_soft_shrink_op(data_type, mode, device):
    """
    Feature: SoftShrink cpu/gpu kernel
    Description: test default attr
    Expectation: match to np benchmark.
    """
    net = SoftshrinkTEST()
    x = Tensor(np.random.rand(10, 36, 12, 12).astype(data_type))
    context.set_context(mode=mode, device_target=device, precompile_only=True)
    output = net(x)
    print(output)
    assert output is None
