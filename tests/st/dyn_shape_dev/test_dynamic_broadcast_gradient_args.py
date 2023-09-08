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
from mindspore import nn
from mindspore.ops import auto_generate as ops


class DynamicBroadcastGradientArgsNet(nn.Cell):
    def __init__(self):
        super(DynamicBroadcastGradientArgsNet, self).__init__()
        self.dynamic_broadcast_gradient_args = ops.DynamicBroadcastGradientArgs()

    @ms.jit
    def construct(self, s0, s1):
        return self.dynamic_broadcast_gradient_args(s0, s1)


def test_dynamic_broadcast_gradient_args():
    """
    Feature: DynamicShape.
    Description: Test DynamicBroadcastGradientArgs with constant arguaments.
    Expectation: No exception.
    """
    ms.context.set_context(precompile_only=True)
    shape0 = (4, 2, 1)
    shape1 = (2, 7)
    net = DynamicBroadcastGradientArgsNet()
    s0, s1 = net(ms.Tensor(shape0), ms.Tensor(shape1))
    print("out:", s0, s1)
