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
        self.fake_quant = P.FakeQuantWithMinMaxPerChannel(num_bits=8, training=False)

    @ms_function
    def construct(self, input, min, max):
        return self.fake_quant(input, min, max)


class Net4bit(nn.Cell):
    def __init__( self):
        super(Net4bit, self).__init__()
        self.fake_quant = P.FakeQuantWithMinMaxPerChannel(num_bits=4, training=False)

    @ms_function
    def construct(self, input, min, max):
        return self.fake_quant(input, min, max)


def test_fakequant1():
    print("")
    np.set_printoptions(precision=3, suppress=True)
    context.set_context(save_graphs=True)

    x = np.array([-0.1,   0.0,   0.1,   0.25,  0.5,    0.75,
                  1.0,   1.25,  1.5,   1.75,  2.0,    2.25,
                  63.0,  63.25, 63.5,  63.7,  63.75,  63.8,
                  63.9, 100.0, 100.0, 100.0, 100.0, 1000.0]).reshape(4, 6, 1, 1).astype(np.float32)
    min = np.array([-0.1, -0.1, -0.1, -0.1]).reshape(4).astype(np.float32)
    max = np.array([63.65, 63.65, 63.65, 63.65]).reshape(4).astype(np.float32)
    fake_qunt_net = Net8bit()
    output = fake_qunt_net(Tensor(x), Tensor(min), Tensor(max))

    print("test_fakequant1 " + "=" * 80)
    expect_result = np.array([0.0,   0.0,   0.0,   0.25,  0.5,    0.75,
                              1.0,   1.25,  1.5,   1.75,  2.0,    2.25,
                              63.0,  63.25, 63.5,  63.75, 63.75,  63.75,
                              63.75, 63.75, 63.75, 63.75, 63.75,  63.75]).reshape(4, 6, 1, 1).astype(np.float32)
    # print("output:{}".format(output))
    # print("expect:{}".format(expect_result))
    assert (output.asnumpy() == expect_result).all()


def test_fakequant2():
    print("")
    np.set_printoptions(precision=3, suppress=True)
    context.set_context(save_graphs=True)

    x = np.array([-0.3,  -0.25, -0.2,   0.0,    0.25,  0.5,
                  0.75,  1.0,   1.25,  1.5,    1.75,  2.0,
                  63.0,  63.25, 63.4,  63.5,   63.6,  63.7,
                  100.0, 100.0, 100.0, 100.0, 100.0, 1000.0]).reshape(4, 3, 2, 1).astype(np.float32)
    min = np.array([-0.125, -0.125, -0.125, -0.125]).reshape(4).astype(np.float32)
    max = np.array([63.625, 63.625, 63.625, 63.625]).reshape(4).astype(np.float32)
    fake_qunt_net = Net8bit()
    output = fake_qunt_net(Tensor(x), Tensor(min), Tensor(max))

    print("test_fakequant2 " + "=" * 80)
    expect_result = np.array([-0.25,  -0.25, -0.25,  0.0,   0.25,   0.5,
                              0.75,   1.0,   1.25,  1.5,   1.75,   2.0,
                              63.0,  63.25, 63.5,  63.5,  63.5,   63.5,
                              63.5,  63.5,  63.5,  63.5,  63.5,   63.5]).reshape(4, 3, 2, 1).astype(np.float32)
    # print("output:{}".format(output))
    # print("expect:{}".format(expect_result))
    assert (output.asnumpy() == expect_result).all()


def test_fakequant3():
    print("")
    np.set_printoptions(precision=3, suppress=True)
    context.set_context(save_graphs=True)

    x = np.array([-0.26, -0.25, -0.24, 0.0, 63.5, 63.6]).reshape(3, 2, 1, 1).astype(np.float32)
    min = np.array([-0.125, -0.125, -0.125]).reshape(3).astype(np.float32)
    max = np.array([63.625, 63.625, 63.625]).reshape(3).astype(np.float32)
    fake_qunt_net = Net8bit()
    output = fake_qunt_net(Tensor(x), Tensor(min), Tensor(max))

    print("test_fakequant3 " + "=" * 80)
    expect_result = np.array([-0.25, -0.25, -0.25, 0.0, 63.5, 63.5]).reshape(3, 2, 1, 1).astype(np.float32)
    # print("output:{}".format(output))
    # print("expect:{}".format(expect_result))
    assert (output.asnumpy() == expect_result).all()


class Net8bitTrain(nn.Cell):
    def __init__(self):
        super(Net8bitTrain, self).__init__()
        self.fake_quant = P.FakeQuantWithMinMaxPerChannel(num_bits=8, training=True, ema=False)

    @ms_function
    def construct(self, input, min, max):
        return self.fake_quant(input, min, max)


def test_fakequant4():
    print("")
    np.set_printoptions(precision=3, suppress=True)
    context.set_context(save_graphs=True)

    x = np.array([-0.3,  -0.25, -0.2,   0.0,    0.25,  0.5,
                  0.75,  1.0,   1.25,  1.5,    1.75,  2.0,
                  63.0,  63.25, 63.4,  63.5,   63.6,  63.7,
                  100.0, 100.0, 100.0, 100.0, 100.0, 1000.0]).reshape(4, 3, 2, 1).astype(np.float32)
    min = np.array([-0.125, -0.125, -0.125, -0.125]).reshape(4).astype(np.float32)
    max = np.array([63.625, 63.625, 63.625, 63.625]).reshape(4).astype(np.float32)
    fake_qunt_net = Net8bitTrain()
    output = fake_qunt_net(Tensor(x), Tensor(min), Tensor(max))

    print("test_fakequant4 " + "=" * 80)
    expect_result = np.array([-0.25,  -0.25, -0.25,  0.0,   0.25,   0.5,
                              0.75,   1.0,   1.25,  1.5,   1.75,   2.0,
                              63.0,  63.25, 63.5,  63.5,  63.5,   63.5,
                              63.5,  63.5,  63.5,  63.5,  63.5,   63.5]).reshape(4, 3, 2, 1).astype(np.float32)
    print("input:{}\n".format(x.reshape(6, 4)))
    print("output:{}".format(output.asnumpy().reshape(6, 4)))
    # print("expect:{}".format(expect_result))
    assert (output.asnumpy() == expect_result).all()