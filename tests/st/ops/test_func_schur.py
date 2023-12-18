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

import numpy as np
import pytest

import mindspore as ms
import mindspore.nn as nn
import mindspore.scipy as scipy
from mindspore import Tensor


class Net(nn.Cell):
    def construct(self, x):
        output_t, output_u = scipy.linalg.schur(x)
        return output_t, output_u


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_schur(mode):
    """
    Feature: scipy.linalg.schur
    Description: Verify the result of scipy.linalg.schur
    Expectation: success
    """
    ms.set_context(mode=mode)
    net = Net()
    x = Tensor(np.asarray([[0.62894315, -0.79162496, 0.41695085],
                           [-0.18607831, -0.6973439, -2.8333368],
                           [0.3804489, -0.3503508, -0.5132092]]), ms.float32)
    output_t, output_u = net(x)
    expect_output_t = Tensor(np.asarray([[1.23472452e+00, 2.16009974e-01, 1.27258015e+00],
                                         [0, -3.75086188e-01, 2.20615458e+00],
                                         [0, 0, -1.44124818e+00]]), ms.float32)
    expect_output_u = Tensor(np.asarray([[8.27908754e-01, -5.40991306e-01, -1.47971660e-01],
                                         [-4.87201214e-01, -8.24394524e-01, 2.88111448e-01],
                                         [2.77852803e-01, 1.66437879e-01, 9.46095228e-01]]), ms.float32)
    assert np.allclose(output_t.asnumpy(), expect_output_t.asnumpy())
    assert np.allclose(output_u.asnumpy(), expect_output_u.asnumpy())
