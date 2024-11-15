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


import pytest
from tests.mark_utils import arg_mark
import mindspore as ms
import mindspore.nn as nn


class Net(nn.Cell):
    def __init__(self):
        super().__init__()
        self.i = 1

    def construct(self, x):
        return x.item()


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_tensor_item_int8(mode):
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = ms.Tensor(1, ms.int8)
    net = Net()
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_tensor_item_uint8(mode):
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = ms.Tensor(1, ms.uint8)
    net = Net()
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_tensor_item_int16(mode):
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = ms.Tensor(1, ms.int16)
    net = Net()
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_tensor_item_uint16(mode):
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = ms.Tensor(1, ms.uint16)
    net = Net()
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_tensor_item_int32(mode):
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = ms.Tensor(1, ms.int32)
    net = Net()
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_tensor_item_uint32(mode):
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = ms.Tensor(1, ms.uint32)
    net = Net()
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_tensor_item_int64(mode):
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = ms.Tensor(1, ms.int64)
    net = Net()
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_tensor_item_uint64(mode):
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = ms.Tensor(1, ms.uint64)
    net = Net()
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_tensor_item_float32(mode):
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = ms.Tensor(1.0, ms.float32)
    net = Net()
    output = net(x)
    assert output == 1.0


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_tensor_item_float64(mode):
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = ms.Tensor(1.0, ms.float64)
    net = Net()
    output = net(x)
    assert output == 1.0


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_tensor_item_bfloat16(mode):
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = ms.Tensor(1.0, ms.bfloat16)
    net = Net()
    output = net(x)
    assert output == 1.0
