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
from mindspore import Tensor
from mindspore.common.parameter import Parameter
from mindspore.ops import functional as F

context.set_context(mode=context.GRAPH_MODE, device_target='CPU')


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64, np.int32])
def test_upsample_linear_1d_f(dtype):
    """
    Feature: UpsampleLinear1D cpu kernel
    Description: test the rightness of UpsampleLinear1D cpu kernel.
    Expectation: the output is same as expect.
    """
    input = Tensor(np.array([[[1, 2, 3],
                              [4, 5, 6]]], dtype=dtype))
    size = Tensor(np.array([6], dtype=np.int32))
    output = F.interpolate(input, size)
    expect = np.array([[[1., 1.4, 1.8, 2.2, 2.6, 3.],
                        [4., 4.4, 4.8, 5.2, 5.6, 6.]]]).astype(np.float32)
    assert np.allclose(output.asnumpy(), expect)
