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

from tests.mark_utils import arg_mark
from mindspore import context
import mindspore as ms
import mindspore.nn as nn

context.set_context(mode=context.PYNATIVE_MODE)


class Net(nn.Cell):
    def __init__(self):
        super().__init__()
        self.i = 1

    def construct(self, x, index=None):
        return x.item(index)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_int8():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor(1, ms.int8)
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_int8_IntIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([1, 2, 3], ms.int8)
    index = 1
    output = net(x, index)
    assert output == 2


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_int8_TupleIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([[1, 2], [3, 4]], ms.int8)
    index = (1, 0)
    output = net(x, index)
    assert output == 3


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_uint8():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    x = ms.Tensor(1, ms.uint8)
    net = Net()
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_uint8_IntIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([1, 2, 3], ms.uint8)
    index = 1
    output = net(x, index)
    assert output == 2


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_uint8_TupleIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([[1, 2], [3, 4]], ms.uint8)
    index = (1, 1)
    output = net(x, index)
    assert output == 4


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_int16():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    x = ms.Tensor(1, ms.int16)
    net = Net()
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_int16_IntIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([1, 2, 3], ms.int16)
    index = 1
    output = net(x, index)
    assert output == 2


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_int16_TupleIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([[1, 2], [3, 4]], ms.int16)
    index = (0, 1)
    output = net(x, index)
    assert output == 2


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_uint16():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    x = ms.Tensor(1, ms.uint16)
    net = Net()
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_uint16_IntIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([1, 2, 3], ms.uint16)
    index = 1
    output = net(x, index)
    assert output == 2


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_uint16_TupleIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([[1, 2], [3, 4]], ms.uint16)
    index = (1, 1)
    output = net(x, index)
    assert output == 4


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_int32():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    x = ms.Tensor(1, ms.int32)
    net = Net()
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_int32_IntIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([1, 2, 3], ms.int32)
    index = 1
    output = net(x, index)
    assert output == 2


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_int32_TupleIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([[1, 2], [3, 4]], ms.int32)
    index = (1, 1)
    output = net(x, index)
    assert output == 4


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_uint32():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    x = ms.Tensor(1, ms.uint32)
    net = Net()
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_uint32_IntIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([1, 2, 3], ms.uint32)
    index = 1
    output = net(x, index)
    assert output == 2


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_uint32_TupleIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([[1, 2], [3, 4]], ms.uint32)
    index = (1, 1)
    output = net(x, index)
    assert output == 4


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_int64():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    x = ms.Tensor(1, ms.int64)
    net = Net()
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_int64_IntIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([1, 2, 3], ms.int64)
    index = 1
    output = net(x, index)
    assert output == 2


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_int64_TupleIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([[1, 2], [3, 4]], ms.int64)
    index = (1, 1)
    output = net(x, index)
    assert output == 4


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_uint64():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    x = ms.Tensor(1, ms.uint64)
    net = Net()
    output = net(x)
    assert output == 1


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_uint64_IntIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([1, 2, 3], ms.uint64)
    index = 1
    output = net(x, index)
    assert output == 2


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_uint64_TupleIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([[1, 2], [3, 4]], ms.uint64)
    index = (1, 1)
    output = net(x, index)
    assert output == 4


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_float32():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    x = ms.Tensor(1.0, ms.float32)
    net = Net()
    output = net(x)
    assert output == 1.0


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_float32_IntIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([1.0, 2.0, 3.0], ms.float32)
    index = 1
    output = net(x, index)
    assert output == 2.0


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_float32_TupleIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([[1.0, 2.0], [3.0, 4.0]], ms.float32)
    index = (1, 1)
    output = net(x, index)
    assert output == 4


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_float64():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    x = ms.Tensor(1.0, ms.float64)
    net = Net()
    output = net(x)
    assert output == 1.0


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_float64_IntIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([1.0, 2.0, 3.0], ms.float64)
    index = 1
    output = net(x, index)
    assert output == 2.0


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_float64_TupleIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([[1.0, 2.0], [3.0, 4.0]], ms.float64)
    index = (1, 1)
    output = net(x, index)
    assert output == 4


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_bfloat16():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    x = ms.Tensor(1.0, ms.bfloat16)
    net = Net()
    output = net(x)
    assert output == x.asnumpy().item(0)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_bfloat16_IntIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([1.0, 2.0, 3.0], ms.bfloat16)
    index = 1
    output = net(x, index)
    assert output == x.asnumpy().item(index)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_item_bfloat16_TupleIndex():
    """
    Feature: tensor.item
    Description: Verify the result of item
    Expectation: success
    """
    net = Net()
    x = ms.Tensor([[1.0, 2.0], [3.0, 4.0]], ms.bfloat16)
    index = (1, 1)
    output = net(x, index)
    assert output == x.asnumpy().item(index)
