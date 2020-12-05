# Copyright 2020 Huawei Technologies Co., Ltd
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

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P


class AddReluNet(nn.Cell):
    def __init__(self):
        super(AddReluNet, self).__init__()
        self.relu = P.ReLU()
        self.add = P.TensorAdd()

    def construct(self, x1, x2):
        y = self.add(x1, x2)
        y = self.relu(y)
        return y


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_add_relu_fusoin():
    np.random.seed(42)
    x1_np = np.random.randn(128, 256, 56, 56).astype(np.float32)
    x2_np = np.random.randn(128, 256, 56, 56).astype(np.float32)

    net = AddReluNet()
    context.set_context(device_target='GPU', mode=context.GRAPH_MODE)
    fusion_output = net(Tensor(x1_np), Tensor(x2_np))

    context.set_context(device_target='GPU', mode=context.PYNATIVE_MODE)
    no_fusion_output = net(Tensor(x1_np), Tensor(x2_np))

    assert np.allclose(fusion_output.asnumpy(), no_fusion_output.asnumpy(), atol=1e-5)
