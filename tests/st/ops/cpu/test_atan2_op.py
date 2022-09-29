# Copyright 2021-2022 Huawei Technologies Co., Ltd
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
from mindspore import context
from mindspore import dtype as msdtype
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, device_target="CPU")


class NetAtan2(nn.Cell):
    def __init__(self):
        super(NetAtan2, self).__init__()
        self.atan2 = P.Atan2()

    def construct(self, x, y):
        return self.atan2(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_atan2():
    np_array = np.array([1, 2, 3, 4, 5]).astype('float32')
    input_x = Tensor(np_array)
    net = NetAtan2()
    output = net(input_x, input_x)
    print(output)
    expect = np.arctan2(np_array, np_array)
    assert np.allclose(output.asnumpy(), expect)

    np_array = np.array([1, 2, 3, 4, 5], dtype=np.float64)
    input_x = Tensor(np_array)
    net = NetAtan2()
    output = net(input_x, input_x)
    print(output)
    expect = np.arctan2(np_array, np_array)
    assert np.allclose(output.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_atan2_cpu_dynamic_shape():
    """
    Feature: test dynamic shape of Atan2.
    Description: test the dynamic shape output of Atan2.
    Expectation: correct output shape.
    """

    x_dyn = Tensor(shape=[None, None, None, None], dtype=msdtype.float32)
    y_dyn = Tensor(shape=[None, None, None, None], dtype=msdtype.float32)
    net = NetAtan2()
    net.set_inputs(x_dyn, y_dyn)
    x = np.random.randn(1, 32, 9, 9)
    y = np.random.randn(1, 32, 9, 9)
    output = net(Tensor(x, msdtype.float32), Tensor(y, msdtype.float32))
    expect_out_shape = (1, 32, 9, 9)
    assert output.asnumpy().shape == expect_out_shape
