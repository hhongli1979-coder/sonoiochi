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
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor


class IntNet(nn.Cell):
    def construct(self, x):
        return int(x)


class FloatNet(nn.Cell):
    def construct(self, x):
        return float(x)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_scalar_convert(mode):
    r"""
    Feature: int(), float(), bool()
    Description: Verify the result of scalar convert
    Expectation: success
    """
    ms.set_context(mode=mode)
    a = Tensor([3.816753178], ms.float32)
    b = Tensor(2, ms.int64)
    net1 = IntNet()
    net2 = FloatNet()
    x = net1(a)
    y = net2(b)
    assert x == 3
    assert y == 2.0
