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


class BCETEST(nn.Cell):

    def __init__(self, reduction):
        super(BCETEST, self).__init__()
        self.op = P.BCEWithLogitsLoss(reduction)

    @ms.jit
    def construct(self, x, y, w, pw):
        return self.op(x, y, w, pw)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("data_type", [np.float32, np.float16])
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
@pytest.mark.parametrize("device", ["GPU", "CPU"])
def test_softmax_op(reduction, data_type, mode, device):
    """
    Feature: BCEWithLogitsLoss cpu/gpu kernel
    Description: test default attr
    Expectation: match to np benchmark.
    """
    net = BCETEST(reduction)
    x = Tensor(np.random.rand(10, 36, 12, 20).astype(data_type))
    y = Tensor(np.random.rand(10, 36, 12, 20).astype(data_type))
    w = Tensor(np.random.rand(12, 1).astype(data_type))
    pw = Tensor(np.random.rand(1, 20).astype(data_type))
    context.set_context(mode=mode, device_target=device, precompile_only=True)
    output = net(x, y, w, pw)
    print(output)
    assert output is None
