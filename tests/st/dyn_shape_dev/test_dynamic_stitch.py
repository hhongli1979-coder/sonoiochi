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
from mindspore import nn, mutable
from mindspore.ops import auto_generate as ops

class DynamicStitchNet(nn.Cell):
    def __init__(self):
        super(DynamicStitchNet, self).__init__()
        self.dynamic_stitch = ops.DynamicStitch()

    @ms.jit
    def construct(self, indices, data):
        return self.dynamic_stitch(indices, data)

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu_training
def test_dynamic_stitch_with_constant_args():
    """
    Feature: DynamicShape.
    Description: Test DynamicStitch with constant arguments.
    Expectation: No exception.
    """
    ms.context.set_context(precompile_only=True)
    x1 = ms.Tensor([6], ms.int32)
    x2 = ms.Tensor(np.array([4, 1]), ms.int32)
    x3 = ms.Tensor(np.array([[5, 2], [0, 3]]), ms.int32)
    y1 = ms.Tensor(np.array([[61, 62]]), ms.int32)
    y2 = ms.Tensor(np.array([[41, 42], [11, 12]]), ms.int32)
    y3 = ms.Tensor(np.array([[[51, 52], [21, 22]], [[1, 2], [31, 32]]]), ms.int32)
    indices = (x1, x2, x3)
    data = (y1, y2, y3)
    net = DynamicStitchNet()
    out = net(indices, data)
    print("out:", out)

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_gpu_training
def test_dynamic_stitch_with_variable_args():
    """
    Feature: DynamicShape.
    Description: Test DynamicStitch with variable arguaments.
    Expectation: No exception.
    """
    ms.context.set_context(precompile_only=True)
    x1 = ms.Tensor([mutable(1)], ms.int32)
    x2 = ms.Tensor(np.array([4, 1]), ms.int32)
    x3 = ms.Tensor(np.array([[5, 2], [0, 3]]), ms.int32)
    y1 = ms.Tensor(np.array([[61, 62]]), ms.int32)
    y2 = ms.Tensor(np.array([[41, 42], [11, 12]]), ms.int32)
    y3 = ms.Tensor(np.array([[[51, 52], [21, 22]], [[1, 2], [31, 32]]]), ms.int32)
    indices = (x1, x2, x3)
    data = (y1, y2, y3)
    net = DynamicStitchNet()
    out = net(indices, data)
    print("out:", out)
