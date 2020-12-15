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
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations._grad_ops as G

context.set_context(mode=context.GRAPH_MODE, enable_graph_kernel=True, device_target="CPU")


class SqueezeNet(Cell):
    def __init__(self):
        super(SqueezeNet, self).__init__()
        self.squeeze = G.Squeeze()

    def construct(self, x):
        return self.squeeze(x)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu_training
@pytest.mark.env_onecard
def test_squeeze_shape_float32():
    input = np.ones(shape=[1, 2, 1, 1, 8, 3, 1]).astype(np.float32)
    output = np.ones(shape=[2, 8, 3]).astype(np.float32)
    net = SqueezeNet()
    result = net(Tensor(input))
    assert np.allclose(result.asnumpy(), output, rtol=1.e-4, atol=1.e-8, equal_nan=True)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu_training
@pytest.mark.env_onecard
def test_squeeze_shape_int32():
    input = np.array([[7], [11]]).astype(np.int32)
    output = np.array([7, 11]).astype(np.int32)
    net = SqueezeNet()
    result = net(Tensor(input))
    assert np.allclose(result.asnumpy(), output, rtol=1.e-4, atol=1.e-8, equal_nan=True)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu_training
@pytest.mark.env_onecard
def test_squeeze_shape_bool():
    input = np.array([[True], [False]]).astype(np.bool_)
    output = np.array([True, False]).astype(np.bool_)
    net = SqueezeNet()
    result = net(Tensor(input))
    assert np.allclose(result.asnumpy(), output, rtol=1.e-4, atol=1.e-8, equal_nan=True)
