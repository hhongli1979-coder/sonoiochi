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
import pytest
import numpy as np
from mindspore.common import mutable
import mindspore.common.dtype as mstype
from mindspore.ops.operations import _sequence_ops as seq
import mindspore.ops.operations as P
from mindspore import context
from mindspore import Tensor
from mindspore.nn import Cell

context.set_context(mode=context.GRAPH_MODE,
                    device_target="CPU", save_graphs=True)


class Net(Cell):
    def __init__(self, axis=0):
        super().__init__()
        self.range = seq.MakeRange()

    def construct(self):
        x = mutable(1)
        z = mutable(3)
        return self.range(x, 10, z)


def dyn_case():
    expect_x = (1, 4, 7)
    net = Net()
    res_x = net()
    assert expect_x == res_x


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu
@pytest.mark.env_onecard
def test_make_ranges():
    """
    Feature: test MakeRange.
    Expectation: the result match with python result
    """
    dyn_case()
