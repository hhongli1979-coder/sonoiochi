# Copyright 2024 Huawei Technologies Co., Ltd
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
from tests.mark_utils import arg_mark
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor


class Net(nn.Cell):
    def construct(self, x, dims):
        return x.flip(dims)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_flip_dims_tuple(mode):
    """
    Feature: tensor.flip
    Description: Verify the result of tensor when dims argument is tuple.
    Expectation: success
    """
    ms.set_context(mode=mode)
    net = Net()
    x = Tensor(np.arange(1, 9).reshape((2, 2, 2)))
    dims_tuple = (0, 2)
    output_x = net(x, dims_tuple)
    expect_output = Tensor([[[6, 5], [8, 7]], [[2, 1], [4, 3]]])
    assert np.allclose(output_x.asnumpy(), expect_output.asnumpy())


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_flip_dims_list(mode):
    """
    Feature: tensor.nan_to_num
    Description:  Verify the result of tensor when argument dims is list.
    Expectation: success
    """
    ms.set_context(mode=mode)
    net = Net()
    x = Tensor(np.arange(1, 9).reshape((2, 2, 2)))
    dims_list = [0, 2]
    output_x = net(x, dims_list)
    expect_output = Tensor([[[6, 5], [8, 7]], [[2, 1], [4, 3]]])
    assert np.allclose(output_x.asnumpy(), expect_output.asnumpy())
