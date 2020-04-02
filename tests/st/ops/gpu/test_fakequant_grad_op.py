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


class Net8bitGrad(nn.Cell):
    def __init__(self, num_bits=8, delay=0):
        super(Net8bitGrad, self).__init__()
        self.fake_quant = P.FakeQuantWithMinMaxGrad(num_bits, delay)

    @ms_function
    def construct(self, grad, input, min, max):
        return self.fake_quant(grad, input, min, max)


def test_fakequant1():
    context.set_context(save_graphs=True)
    grad = np.random.rand(1,1,1,6).astype(np.float32)
    input = np.array([-0.26, -0.25, -0.24, 0.0, 63.5, 63.6]).reshape(1, 1, 1, 6).astype(np.float32)
    min = np.array([-0.125]).reshape(1).astype(np.float32)
    max = np.array([63.625]).reshape(1).astype(np.float32)
    global_step = np.array([100]).reshape(1).astype(np.int32)
    fake_qunt_net = Net8bitGrad()
    output = fake_qunt_net(Tensor(grad), Tensor(input), Tensor(min), Tensor(max))

    print("=" * 80)
    grad[:,:,:,0] = 0.0
    grad[:,:,:,5] = 0.0
    expect_result = grad
    print("op output:{}".format(output))
    print("expect output:{}".format(expect_result))
    assert (output.asnumpy() == expect_result).all()
    context.set_context(save_graphs=False)


def test_fakequant2():
    context.set_context(save_graphs=True)
    grad = np.random.rand(1,1,1,6).astype(np.float32)
    input = np.array([-0.26, -0.25, -0.24, 0.0, 63.5, 63.6]).reshape(1, 1, 1, 6).astype(np.float32)
    min = np.array([-0.125]).reshape(1).astype(np.float32)
    max = np.array([63.625]).reshape(1).astype(np.float32)
    global_step = np.array([0]).reshape(1).astype(np.int32)
    fake_qunt_net = Net8bitGrad(delay=10)
    output = fake_qunt_net(Tensor(grad), Tensor(input), Tensor(min), Tensor(max))

    print("=" * 80)
    expect_result = grad
    print("op output:{}".format(output))
    print("expect output:{}".format(expect_result))
    assert (output.asnumpy() == expect_result).all()
    context.set_context(save_graphs=False)
