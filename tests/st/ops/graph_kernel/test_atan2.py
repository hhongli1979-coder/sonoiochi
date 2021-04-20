# Copyright 2020-2021 Huawei Technologies Co., Ltd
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
from mindspore import ops


class Net(Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.atan2 = ops.Atan2()

    def construct(self, x, y):
        return self.atan2(x, y)


def get_output(x, y, enable_graph_kernel=False):
    context.set_context(enable_graph_kernel=enable_graph_kernel)
    net = Net()
    return net(x, y)


def run_test(dtype):
    np.random.seed(0)
    x = Tensor(np.random.normal(0, 1, [2, 3, 4, 3]).astype(dtype))
    y = Tensor(np.random.normal(0, 1, [2, 3, 4, 3]).astype(dtype))
    expected = get_output(x, y, False)
    actual = get_output(x, y, True)
    assert np.allclose(expected.asnumpy(), actual.asnumpy(), 1.e-4, 1.e-7)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_atan2_gpu_0():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    run_test('float16')


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_atan2_gpu_1():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    run_test('float32')
