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
import pytest

import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor


class PadFuncDynNet(nn.Cell):
    def __init__(self):
        super(PadFuncDynNet, self).__init__()
        self.unique = ops.Unique()
        self.gather = ops.Gather()

    def construct(self, indices, axis, x, paddings):
        unique_indices, _ = self.unique(indices)
        x = self.gather(x, unique_indices, axis)
        return ops.pad(x, paddings)


def dyn_case():
    x = np.array([[[1, 2], [3, 4]],
                  [[5, 6], [7, 8]],
                  [[9, 10], [11, 12]]], dtype=np.float32)
    indices = np.array([0, 1, 1], dtype=np.int32)
    paddings = np.array(((1, 1), (0, 0), (1, 1)), dtype=np.int32)
    expect = np.pad(x[0:2, :, :], ((1, 1), (0, 0), (1, 1)), "constant", constant_values=0)

    net = PadFuncDynNet()
    output = net(Tensor(indices), 0, Tensor(x), Tensor(paddings))
    assert np.allclose(expect, output.asnumpy())


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_pad_dyn_ascend():
    """
    Feature: test ops.pad dynamic shape on Ascend.
    Description: input x is dynamic shape.
    Expectation: the result match with numpy result
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    dyn_case()
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    dyn_case()
