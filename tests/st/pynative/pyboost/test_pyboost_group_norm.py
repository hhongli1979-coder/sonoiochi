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
import pytest
import numpy as np
import mindspore as ms
from mindspore import Tensor, context
import mindspore.nn as nn


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.group_norm = nn.GroupNorm(2, 2, dtype=ms.float16)

    def construct(self, x):
        out = self.group_norm(x)
        return out


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_group_norm_ascend():
    """
    Feature: test group_norm operator
    Description: test group_norm run by pyboost
    Expectation: success
    """
    context.set_context(device_target="Ascend")
    net = Net()
    x = Tensor(np.ones([1, 2, 4, 4], np.float16))
    output = net(x)
    expect_output_shape = (1, 2, 4, 4)
    assert np.allclose(expect_output_shape, output.shape)
