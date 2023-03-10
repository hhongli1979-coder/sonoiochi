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
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
from mindspore import ops


class Net(nn.Cell):
    def construct(self, a, b, axes=2):
        return ops.tensordot(a, b, axes)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensordot(mode):
    """
    Feature: tensordot
    Description: Verify the result of tensordot
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor(np.arange(1, 13).reshape(2, 3, 2))
    y = Tensor(np.arange(1, 13).reshape(3, 2, 2))
    axes = [[1, 0], [0, 1]]
    net = Net(x, y, axes)
    output = net([x, y])
    expect_output = np.array([[266, 302], [302, 344]])
    assert np.allclose(output.asnumpy(), expect_output)
