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
    def construct(self, input_x, bins, range_value, weight, density):
        return ops.histogramdd(input_x, bins, range=range_value, weight=weight, density=density)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_histogramdd_with_weight_tensor(mode):
    """
    Feature: test ops.histogramdd
    Description: verify the result of histogramdd
    Expectation: assertion success
    """
    ms.set_context(mode=mode)
    net = Net()

    input_x = Tensor([[0., 1.], [1., 0.], [2., 0.], [2., 2.]])
    bins = [3, 3]

    weights = Tensor([1., 2., 4., 8.])
    hist, bin_edges = net(input_x, bins, None, weights, False)

    expect_hist = np.array([[0., 1., 0.],
                            [2., 0., 0.],
                            [4., 0., 8.]])
    expect_bin_edges = (np.array([0.0000, 0.6666666865, 1.33333325386, 2.0000]),
                        np.array([0.0000, 0.6666666865, 1.33333325386, 2.0000]))

    assert np.allclose(hist.asnumpy(), expect_hist)
    for (bin_edge, expect_bin_edge) in zip(bin_edges, expect_bin_edges):
        assert np.allclose(bin_edge.asnumpy(), expect_bin_edge)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_histogramdd_with_density_true(mode):
    """
    Feature: test ops.histogramdd
    Description: verify the result of histogramdd
    Expectation: assertion success
    """
    ms.set_context(mode=mode)
    net = Net()

    input_x = Tensor([[0., 0.], [1., 1.], [2., 2.]])
    bins = [2, 2]
    range_value = [0., 1., 0., 1.]
    hist, bin_edges = net(input_x, bins, range_value, None, True)

    expect_hist = np.array([[2., 0.],
                            [0., 2.]])
    expect_bin_edges = (np.array([0.0000, 0.5000, 1.0000]), np.array([0.0000, 0.5000, 1.0000]))
    assert np.allclose(hist.asnumpy(), expect_hist)
    for (bin_edge, expect_bin_edge) in zip(bin_edges, expect_bin_edges):
        assert np.allclose(bin_edge.asnumpy(), expect_bin_edge)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_histogramdd_normal(mode):
    """
    Feature: test ops.histogramdd
    Description: verify the result of histogramdd
    Expectation: assertion success
    """
    ms.set_context(mode=mode)
    net = Net()

    input_x = Tensor([[0., 1.], [1., 0.], [2., 0.], [2., 2.]])
    bins = [3, 3]
    hist, bin_edges = net(input_x, bins, None, None, False)

    expect_hist = np.array([[0., 1., 0.],
                            [1., 0., 0.],
                            [1., 0., 1.]])
    expect_bin_edges = (np.array([0.0000, 0.6666666865, 1.33333325386, 2.0000]),
                        np.array([0.0000, 0.6666666865, 1.33333325386, 2.0000]))
    assert np.allclose(hist.asnumpy(), expect_hist)
    for (bin_edge, expect_bin_edge) in zip(bin_edges, expect_bin_edges):
        assert np.allclose(bin_edge.asnumpy(), expect_bin_edge)
