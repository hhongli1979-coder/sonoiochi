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
# ============================================================================
import numpy as np
import pytest
import mindspore.context as context
import mindspore.nn as nn
import mindspore.common.dtype as mstype
from mindspore import Tensor
from mindspore.ops import operations as P

# context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

class NetFloorDiv(nn.Cell):
    def __init__(self):
        super(NetFloorDiv, self).__init__()
        self.floordiv = P.FloorDiv()

    def construct(self, x, w):
        return self.floordiv(x, w)

def test_floordiv():
    x = Tensor([1, 2, 3])
    w = Tensor([1, 2, 3])
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    floordiv = NetFloorDiv()
    output = floordiv(x, w)
    assert np.sum(output .asnumpy()) == 3
