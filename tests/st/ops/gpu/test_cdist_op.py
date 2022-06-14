# Copyright 2022 Huawei Technologies Co., Ltd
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
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P


class CdistNet(nn.Cell):
    def __init__(self, p=2.0):
        super(CdistNet, self).__init__()
        self.Cdist = P.Cdist(p=p)

    def construct(self, x1, x2):
        return self.Cdist(x1, x2)


def cdist_graph(x1, x2, p):
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    net = CdistNet(p)
    output_ms = net(x1, x2)
    return output_ms


def cdist_pynative(x1, x2, p):
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    net = CdistNet(p)
    output_ms = net(x1, x2)
    return output_ms


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('dtype, eps', [(np.float16, 1.0e-3), (np.float32, 1.0e-6), (np.float64, 1.0e-6)])
def test_Cdist_normal(dtype, eps):
    """
    Feature: Cdist gpu kernel
    Description: test the Cdist p = 2.0.
    Expectation: the output matches numpy
    """
    x1 = Tensor(np.array([[[1.0, 1.0], [2.0, 2.0]]]).astype(np.float32))
    x2 = Tensor(np.array([[[3.0, 3.0], [3.0, 3.0]]]).astype(np.float32))
    output = cdist_graph(x1, x2, 8)
    expect = np.array([[[2.1810155, 2.1810155], [1.0905077, 1.0905077]]]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('dtype, eps', [(np.float16, 1.0e-3), (np.float32, 1.0e-6), (np.float64, 1.0e-6)])
def test_pdist_zero(dtype, eps):
    """
    Feature: Pdist gpu kernel
    Description: test the Pdist p = 0.0.
    Expectation: the output matches numpy
    """
    x1 = Tensor(np.array([[[1.0, 1.0], [2.0, 2.0]]]).astype(np.float32))
    x2 = Tensor(np.array([[[3.0, 3.0], [3.0, 3.0]]]).astype(np.float32))
    output = cdist_graph(x1, x2, 0.)
    expect = np.array([[[2.0, 2.0], [2.0, 2.0]]]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('dtype, eps', [(np.float16, 1.0e-3), (np.float32, 1.0e-6), (np.float64, 1.0e-6)])
def test_pdist_one(dtype, eps):
    """
    Feature: Pdist gpu kernel
    Description: test the Pdist p = inf.
    Expectation: the output matches numpy
    """
    x1 = Tensor(np.array([[[1.0, 1.0], [2.0, 2.0]]]).astype(np.float32))
    x2 = Tensor(np.array([[[3.0, 3.0], [3.0, 3.0]]]).astype(np.float32))
    output = cdist_graph(x1, x2, 1.)
    expect = np.array([[[4.0, 4.0], [2.0, 2.0]]]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('dtype, eps', [(np.float16, 1.0e-3), (np.float32, 1.0e-6), (np.float64, 1.0e-6)])
def test_pdist_inf(dtype, eps):
    """
    Feature: Pdist gpu kernel
    Description: test the Pdist p = inf.
    Expectation: the output matches numpy
    """
    x1 = Tensor(np.array([[[1.0, 1.0], [2.0, 2.0]]]).astype(np.float32))
    x2 = Tensor(np.array([[[3.0, 3.0], [3.0, 3.0]]]).astype(np.float32))
    output = cdist_graph(x1, x2, float('inf'))
    expect = np.array([[[2., 2.], [1., 1.]]]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect).all()
