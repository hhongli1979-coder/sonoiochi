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
from mindspore.ops import operations as P

class DynamicRangeNet(nn.Cell):
    def __init__(self, start, end, delta):
        super(DynamicRangeNet, self).__init__()
        self.dynamic_range = P.DynamicRange()
        self.start = start
        self.end = end
        self.delta = delta

    def construct(self):
        return self.dynamic_range(self.start, self.end, self.delta)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_dynamic_range_graph_int():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")

    dynamic_range_net = DynamicRangeNet(2, 5, 1)
    ms_out = dynamic_range_net().asnumpy()
    np_expected = np.array([2, 3, 4])
    np.testing.assert_array_equal(ms_out, np_expected)

    dynamic_range_net = DynamicRangeNet(-24, 1, 4)
    ms_out = dynamic_range_net().asnumpy()
    np_expected = np.array([-24, -20, -16, -12, -8, -4, 0])
    np.testing.assert_array_equal(ms_out, np_expected)

    dynamic_range_net = DynamicRangeNet(8, 1, -1)
    ms_out = dynamic_range_net().asnumpy()
    np_expected = np.array([8, 7, 6, 5, 4, 3, 2])
    np.testing.assert_array_equal(ms_out, np_expected)

    dynamic_range_net = DynamicRangeNet(3, -11, -5)
    ms_out = dynamic_range_net().asnumpy()
    np_expected = np.array([3, -2, -7])
    np.testing.assert_array_equal(ms_out, np_expected)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_dynamic_range_graph_float():
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")

    dynamic_range_net = DynamicRangeNet(2.3, 5.5, 1.2)
    ms_out = dynamic_range_net().asnumpy()
    np_expected = np.array([2.3, 3.5, 4.7])
    np.testing.assert_array_almost_equal(ms_out, np_expected)

    dynamic_range_net = DynamicRangeNet(-4.2, -1.2, 1.5)
    ms_out = dynamic_range_net().asnumpy()
    np_expected = np.array([-4.2, -2.7])
    np.testing.assert_array_almost_equal(ms_out, np_expected)

    dynamic_range_net = DynamicRangeNet(8.0, 1.0, -1.0)
    ms_out = dynamic_range_net().asnumpy()
    np_expected = np.array([8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0])
    np.testing.assert_array_almost_equal(ms_out, np_expected)

    dynamic_range_net = DynamicRangeNet(1.5, -11.0, -18.9)
    ms_out = dynamic_range_net().asnumpy()
    np_expected = np.array([1.5])
    np.testing.assert_array_almost_equal(ms_out, np_expected)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_dynamic_range_pynative_int():
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")

    dynamic_range = P.DynamicRange()
    ms_out = dynamic_range(2, 5, 1).asnumpy()
    np_expected = np.array([2, 3, 4])
    np.testing.assert_array_equal(ms_out, np_expected)

    dynamic_range = P.DynamicRange()
    ms_out = dynamic_range(-24, 1, 4).asnumpy()
    np_expected = np.array([-24, -20, -16, -12, -8, -4, 0])
    np.testing.assert_array_equal(ms_out, np_expected)

    dynamic_range = P.DynamicRange()
    ms_out = dynamic_range(8, 1, -1).asnumpy()
    np_expected = np.array([8, 7, 6, 5, 4, 3, 2])
    np.testing.assert_array_equal(ms_out, np_expected)

    dynamic_range = P.DynamicRange()
    ms_out = dynamic_range(3, -11, -5).asnumpy()
    np_expected = np.array([3, -2, -7])
    np.testing.assert_array_equal(ms_out, np_expected)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_dynamic_range_pynative_float():
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")

    dynamic_range = P.DynamicRange()
    ms_out = dynamic_range(2.3, 5.5, 1.2).asnumpy()
    np_expected = np.array([2.3, 3.5, 4.7])
    np.testing.assert_array_almost_equal(ms_out, np_expected)

    dynamic_range = P.DynamicRange()
    ms_out = dynamic_range(-4.2, -1.2, 1.5).asnumpy()
    np_expected = np.array([-4.2, -2.7])
    np.testing.assert_array_almost_equal(ms_out, np_expected)

    dynamic_range = P.DynamicRange()
    ms_out = dynamic_range(8.0, 1.0, -1.0).asnumpy()
    np_expected = np.array([8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0])
    np.testing.assert_array_almost_equal(ms_out, np_expected)

    dynamic_range = P.DynamicRange()
    ms_out = dynamic_range(1.5, -11.0, -18.9).asnumpy()
    np_expected = np.array([1.5])
    np.testing.assert_array_almost_equal(ms_out, np_expected)
