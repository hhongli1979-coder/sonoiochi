# Copyright 2019 Huawei Technologies Co., Ltd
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

from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.nn as nn
from mindspore.common.api import ms_function
import numpy as np
import mindspore.context as context


context.set_context(backend_policy="ms", device_target="GPU")

class Net8bit(nn.Cell):
    def __init__(self):
        super(Net8bit, self).__init__()
        self.fake_quant = P.FakeQuantWithMinMax(num_bits=8, training=False)

    @ms_function
    def construct(self, input, min, max):
        return self.fake_quant(input, min, max)


class Net4bit(nn.Cell):
    def __init__( self):
        super(Net4bit, self).__init__()
        self.fake_quant = P.FakeQuantWithMinMax(num_bits=4, training=False)

    @ms_function
    def construct(self, input, min, max):
        return self.fake_quant(input, min, max)


def test_fakequant1():
    context.set_context(save_graphs=True)

    x = np.array([0., 0., 0., 0., 0., 0.]).reshape(1, 1, 1, 6).astype(np.float32)
    min = np.array([0.]).reshape(1).astype(np.float32)
    fake_qunt_net = Net8bit()
    output = fake_qunt_net(Tensor(x), Tensor(min), Tensor(max))

    print("test_fakequant1 " + "=" * 80)
    expect_result = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect_result).all()

    context.set_context(save_graphs=False)


def test_fakequant2():
    context.set_context(save_graphs=True)

    x = np.array([-10.1, -10.0, -9.9, -9.75, 53.75, 53.8]).reshape(1, 1, 1, 6).astype(np.float32)
    min = np.array([-10.0]).reshape(1).astype(np.float32)
    max = np.array([53.75]).reshape(1).astype(np.float32)
    fake_qunt_net = Net8bit()
    output = fake_qunt_net(Tensor(x), Tensor(min), Tensor(max))

    print("test_fakequant2 " + "=" * 80)
    expect_result = np.array([-10.0, -10.0, -10.0, -9.75, 53.75, 53.75]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect_result).all()

    context.set_context(save_graphs=False)


def test_fakequant3():
    context.set_context(save_graphs=True)

    x = np.array([-0.1, 0.0, 0.1, 0.25, 63.75, 63.8]).reshape(1, 1, 1, 6).astype(np.float32)
    min = np.array([-0.1]).reshape(1).astype(np.float32)
    max = np.array([63.65]).reshape(1).astype(np.float32)
    fake_qunt_net = Net8bit()
    output = fake_qunt_net(Tensor(x), Tensor(min), Tensor(max))

    print("test_fakequant3 " + "=" * 80)
    expect_result = np.array([-0.0, 0.0, 0.0, 0.25, 63.75, 63.75]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect_result).all()

    context.set_context(save_graphs=False)


def test_fakequant4():
    context.set_context(save_graphs=True)

    x = np.array([-0.26, -0.25, -0.24, 0.0, 63.5, 63.6]).reshape(1, 1, 1, 6).astype(np.float32)
    min = np.array([-0.125]).reshape(1).astype(np.float32)
    max = np.array([63.625]).reshape(1).astype(np.float32)
    fake_qunt_net = Net8bit()
    output = fake_qunt_net(Tensor(x), Tensor(min), Tensor(max))

    print("test_fakequant4 " + "=" * 80)
    expect_result = np.array([-0.25, -0.25, -0.25, 0.0, 63.5, 63.5]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect_result).all()

    context.set_context(save_graphs=False)


def test_fakequant5():
    context.set_context(save_graphs=True)
    x = np.array([-63.80, -63.75, -63.70, -63.5, 0.0, 0.1]).reshape(1, 1, 1, 6).astype(np.float32)
    min = np.array([-63.65]).reshape(1).astype(np.float32)
    max = np.array([0.1]).reshape(1).astype(np.float32)
    fake_qunt_net = Net8bit()
    output = fake_qunt_net(Tensor(x), Tensor(min), Tensor(max))

    print("test_fakequant5 " + "=" * 80)
    expect_result = np.array([-63.75, -63.75, -63.75, -63.5, 0.0, 0.0]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect_result).all()

    context.set_context(save_graphs=False)


def test_fakequant6():
    # Original quantization range: [-6 + 0 / 2, -6 + 15 / 2], scale: 1/2.
    # Original zero point: 12, no nudging necessary.
    # Expected quantized values: -6, -5.5, ..., 1.5.
    context.set_context(save_graphs=True)

    x = np.array([-6.1, -6.0, -5.9, -5.5, 1.5, 1.6]).reshape(1, 1, 1, 6).astype(np.float32)
    min = np.array([-6.0]).reshape(1).astype(np.float32)
    max = np.array([1.5]).reshape(1).astype(np.float32)
    fake_qunt_net = Net4bit()
    output = fake_qunt_net(Tensor(x), Tensor(min), Tensor(max))

    print("test_fakequant6 " + "=" * 80)
    expect_result = np.array([-6.0, -6.0, -6.0, -5.5, 1.5, 1.5]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect_result).all()

    context.set_context(save_graphs=False)


def test_fakequant7():
    # Original quantization range: [-6 + 0 / 2, -6 + 15 / 2], scale: 1/2.
    # Original zero point: 12, no nudging necessary.
    # Expected quantized values: -6, -5.5, ..., 1.5.
    context.set_context(save_graphs=True)

    x = np.array([-0.1, 0.0, 0.1, 0.5, 7.5, 7.6]).reshape(1, 1, 1, 6).astype(np.float32)
    min = np.array([-0.1]).reshape(1).astype(np.float32)
    max = np.array([7.4]).reshape(1).astype(np.float32)
    fake_qunt_net = Net4bit()
    output = fake_qunt_net(Tensor(x), Tensor(min), Tensor(max))

    print("test_fakequant7 " + "=" * 80)
    expect_result = np.array([-0.0, 0.0, 0.0, 0.5, 7.5, 7.5]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect_result).all()

    context.set_context(save_graphs=False)


def test_fakequant8():
    # Original quantization range: [-6 + 0 / 2, -6 + 15 / 2], scale: 1/2.
    # Original zero point: 12, no nudging necessary.
    # Expected quantized values: -6, -5.5, ..., 1.5.
    context.set_context(save_graphs=True)

    x = np.array([-0.6, -0.5, -0.24, 0.0, 7.0, 7.1]).reshape(1, 1, 1, 6).astype(np.float32)
    min = np.array([-0.4]).reshape(1).astype(np.float32)
    max = np.array([7.1]).reshape(1).astype(np.float32)
    fake_qunt_net = Net4bit()
    output = fake_qunt_net(Tensor(x), Tensor(min), Tensor(max))

    print("test_fakequant8 " + "=" * 80)
    expect_result = np.array([-0.5, -0.5, -0.00, 0.0, 7.0, 7.0]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect_result).all()

    context.set_context(save_graphs=False)


def test_fakequant9():
    # Original quantization range: [-6 + 0 / 2, -6 + 15 / 2], scale: 1/2.
    # Original zero point: 12, no nudging necessary.
    # Expected quantized values: -6, -5.5, ..., 1.5.
    context.set_context(save_graphs=True)

    x = np.array([-7.6111, -7.5222, -7.433333, -7.21111, 0.08888, 0.1]).reshape(1, 1, 1, 6).astype(np.float32)
    min = np.array([-7.3]).reshape(1).astype(np.float32)
    max = np.array([0.2]).reshape(1).astype(np.float32)
    fake_qunt_net = Net4bit()
    output = fake_qunt_net(Tensor(x), Tensor(min), Tensor(max))

    print("test_fakequant9 " + "=" * 80)
    expect_result = np.array([-7.5, -7.5, -7.5, -7.0, 0.0, 0.0]).astype(np.float32)
    print("x:{}".format(x))
    print("output:{}".format(output))
    print("expect_result:{}".format(expect_result))
    assert (output.asnumpy() == expect_result).all()

    context.set_context(save_graphs=False)


class Net8bitWithParameter(nn.Cell):
    def __init__(self, num_bits, ema, ema_decay, training):
        super(Net8bitWithParameter, self).__init__()
        self.fake_quant = P.FakeQuantWithMinMax(num_bits=num_bits, training=training)

    @ms_function
    def construct(self, input, min, max):
        return self.fake_quant(input, min, max)


def test_fakequant10():
    context.set_context(save_graphs=True)

    x = np.array([-0.26, -0.25, -0.24, 0.0, 63.5, 63.6]).reshape(1, 1, 1, 6).astype(np.float32)
    min = np.array([-0.125]).reshape(1).astype(np.float32)
    max = np.array([63.625]).reshape(1).astype(np.float32)
    fake_qunt_net = Net8bitWithParameter(num_bits=8, ema=False, ema_decay=0.999, training=True)
    output = fake_qunt_net(Tensor(x), Tensor(min), Tensor(max))

    print("test_fakequant10 " + "=" * 80)
    expect_result = np.array([-0.26, -0.25, -0.24, 0.0, 63.5, 63.6]).astype(np.float32)
    print("output:{}".format(output))
    print("expect:{}".format(expect_result))
    assert (output.asnumpy() == expect_result).all()

    context.set_context(save_graphs=False)
