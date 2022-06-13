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
""" test_unpack_call """
import mindspore
import mindspore.nn as nn
from mindspore import Tensor
import numpy as np


def test_unpack_call():
    """
    Feature: Support unpack call with tensor and *args
    Description: Support unpack call with tensor and *args
    Expectation: No exception.
    """
    class SimpleNet(nn.Cell):
        def construct(self, x, y, *args):
            res = x + y
            return res

    x1, x2, x3, x4 = Tensor(np.array([1, 2, 3, 4, 5, 6, 7, 8])), \
                     Tensor(np.array([1, 2, 3, 4, 5, 6, 7, 8])), \
                     Tensor(np.random.random(size=(1, 8)), dtype=mindspore.float32), \
                     Tensor(np.random.random(size=(1, 8)), dtype=mindspore.float32)

    net = SimpleNet()
    res = net(x1, x2, x3, x4)
    assert np.all(res.asnumpy() == np.array([2, 4, 6, 8, 10, 12, 14, 16]))
