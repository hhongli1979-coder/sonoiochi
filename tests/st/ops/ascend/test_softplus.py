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
import mindspore.nn as nn
from mindspore import Tensor


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.softplus = nn.Softplus()

    def construct(self, x):
        return self.softplus(x)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_softplus_normal():
    """
    Feature: Softplus
    Description: Verify the result of Softplus
    Expectation: success
    """
    net = Net()
    a = Tensor(np.array([1, 2, 3, 4, 5]).astype(np.float32))
    output = net(a)
    expected_output = np.array([1.3133, 2.1269, 3.0486, 4.0181, 5.0067]).astype(np.float32)
    assert np.allclose(output.asnumpy(), expected_output, rtol=0.0001, atol=0.0001)
