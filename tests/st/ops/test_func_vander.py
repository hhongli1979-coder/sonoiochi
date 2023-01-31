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
    def construct(self, x, N=None, increasing=False):
        return ops.vander(x, N, increasing)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_vander(mode):
    """
    Feature: vander
    Description: Verify the result of vander
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor([12., -51, 4], dtype=ms.int32)
    net = Net()
    output = net(x)
    expect_output = np.array([[144, 12, 1], [2601, -51, 1], [16, 4, 1]], dtype=np.int32)
    assert np.allclose(output.asnumpy(), expect_output)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_vander_01(mode):
    """
    Feature: vander
    Description: Verify the result of vander
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor([3.5, 1, -0.2])
    n = 4
    net = Net(x, n, increasing=True)
    output = net(x)
    expect_output = np.array([[1.0000e+00, 3.5000e+00, 1.2250e+01, 4.2875e+01],
                              [1.0000e+00, 1.0000e+00, 1.0000e+00, 1.0000e+00],
                              [1.0000e+00, -2.0000e-01, 4.0000e-02, -8.0000e-03]], dtype=np.float32)
    assert np.allclose(output.asnumpy(), expect_output)
