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
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, nn, ops


class Net(nn.Cell):
    def construct(self, input_x, bins, range_value, weights, density):
        return ops.histogram(input_x, bins, range=range_value, weight=weights, density=density)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_histogram_normal(mode):
    """
    Feature: test ops.histogram
    Description: verify the result of histogram
    Expectation: assertion success
    """
    ms.set_context(mode=mode)
    net = Net()

    input_x = Tensor([1., 2, 1])
    bins = 4
    range_tensor = (0., 3.)
    weights = Tensor([1., 2., 4.])
    expect_hist = np.array([0., 5., 2., 0.])
    expect_bin_edges = np.array([0.0000, 0.7500, 1.5000, 2.2500, 3.0000])
    hist, bin_edges = net(input_x, bins, range_tensor, weights, False)
    assert np.allclose(hist.asnumpy(), expect_hist)
    assert np.allclose(bin_edges.asnumpy(), expect_bin_edges)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_histogram_with_density_true(mode):
    """
    Feature: test ops.histogram
    Description: verify the result of histogram
    Expectation: assertion success
    """
    ms.set_context(mode=mode)
    net = Net()

    input_x = Tensor([1., 2, 1])
    bins = 4
    range_tensor = (0., 3.)
    weights = Tensor([1., 2., 4.])
    hist, bin_edges = net(input_x, bins, range_tensor, weights, True)
    expect_hist = np.array([0., 0.952380955, 0.380952388, 0.])
    expect_bin_edges = np.array([0., 0.75, 1.5, 2.25, 3.])
    assert np.allclose(hist.asnumpy(), expect_hist)
    assert np.allclose(bin_edges.asnumpy(), expect_bin_edges)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_histogram_with_bins_tensor(mode):
    """
    Feature: test ops.histogram
    Description: verify the result of histogram
    Expectation: assertion success
    """
    ms.set_context(mode=mode)
    net = Net()
    input_x = Tensor([1., 2, 1])
    bins = Tensor([0, 1, 2])
    hist, bin_edges = net(input_x, bins, None, None, False)
    expect_hist = np.array([0., 3.])
    expect_bin_edges = np.array([0., 1., 2.])
    assert np.allclose(hist.asnumpy(), expect_hist)
    assert np.allclose(bin_edges.asnumpy(), expect_bin_edges)
