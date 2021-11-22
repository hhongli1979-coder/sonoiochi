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
import mindspore
import numpy as np
import pytest

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor

class TensorArrayNet(nn.Cell):
    def __init__(self, dtype, element_shape):
        super(TensorArrayNet, self).__init__()
        self.ta = nn.TensorArray(dtype, element_shape)

    def construct(self, index, value):
        for i in range(2):
            for _ in range(10):
                self.ta.write(index, value)
                index += 1
                value += 1
            if i == 0:
                self.ta.clear()
                index = 0
        v = self.ta.read(index-1)
        s = self.ta.stack()
        self.ta.close()
        return v, s

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_TensorArray():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    index = Tensor(0, mindspore.int32)
    value = Tensor(5, mindspore.int32)
    ta = TensorArrayNet(dtype=mindspore.int32, element_shape=())
    v, s = ta(index, value)
    expect_v = 24
    expect_s = [15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
    assert np.allclose(s.asnumpy(), expect_s)
    assert np.allclose(v.asnumpy(), expect_v)

    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    ta = nn.TensorArray(mindspore.int64, ())
    for i in range(5):
        ta.write(i, 99)
    v = ta.read(0)
    s = ta.stack()
    expect_v = 99
    expect_s = [99, 99, 99, 99, 99]
    assert np.allclose(s.asnumpy(), expect_s)
    assert np.allclose(v.asnumpy(), expect_v)
    ta.clear()
    ta.write(0, 88)
    v = ta.read(0)
    s = ta.stack()
    ta.close()
    expect_v = 88
    expect_s = [88]
    assert np.allclose(s.asnumpy(), expect_s)
    assert np.allclose(v.asnumpy(), expect_v)
