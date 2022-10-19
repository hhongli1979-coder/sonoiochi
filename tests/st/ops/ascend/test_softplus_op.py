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

import mindspore.nn as nn
from mindspore import Tensor
import mindspore.context as context
from mindspore.ops import functional as F
from mindspore.common import dtype as mstype


class SoftplusFuncNet(nn.Cell):
    def construct(self, x):
        return F.softplus(x)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_softplus_functional_api_modes(mode):
    """
    Feature: Test softplus functional api.
    Description: Test softplus functional api for Graph and PyNative modes.
    Expectation: The result softplus to the expect value.
    """
    context.set_context(mode=mode, device_target="Ascend")
    x = Tensor([1, 2, 3, 4, 5], mstype.float32)
    net = SoftplusFuncNet()
    output = net(x)
    expected = np.array([1.3132615, 2.126928, 3.0485873, 4.01815, 5.0067153], np.float32)
    np.testing.assert_array_almost_equal(output.asnumpy(), expected, decimal=4)
