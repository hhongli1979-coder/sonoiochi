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


class SoftMarginLossFuncNet(nn.Cell):
    def construct(self, logits, labels):
        return F.soft_margin_loss(logits, labels)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_soft_margin_loss_functional_api_modes(mode):
    """
    Feature: Test soft_margin_loss functional api.
    Description: Test soft_margin_loss functional api for Graph and PyNative modes.
    Expectation: The result match to the expect value.
    """
    context.set_context(mode=mode, device_target="Ascend")
    logits = Tensor([[0.3, 0.7], [0.5, 0.5]], mstype.float32)
    labels = Tensor([[-1, 1], [1, -1]], mstype.float32)
    net = SoftMarginLossFuncNet()
    output = net(logits, labels)
    expected = np.array([0.6764238], np.float32)
    np.testing.assert_array_almost_equal(output.asnumpy(), expected, decimal=4)
