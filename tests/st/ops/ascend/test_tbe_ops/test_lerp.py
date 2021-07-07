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
from mindspore.ops.composite.base import GradOperation
import numpy as np

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P


class NetLerp(nn.Cell):
    def __init__(self):
        super(NetLerp, self).__init__()
        self.lerp = P.Lerp()

    def construct(self, start, end, weight):
        return self.lerp(start, end, weight)


class Grad(nn.Cell):
    def __init__(self, network):
        super(Grad, self).__init__()
        self.grad = GradOperation(get_all=True, sens_param=False)
        self.network = network

    def construct(self, start, end, weight, output_grad):
        gout = self.grad(self.network)(start, end, weight, output_grad)
        return gout


def test_lerp():
    start = Tensor(np.array([[1., 2., 3., 4.]]).astype(np.float32))
    end = Tensor(np.array([[10., 10., 10., 10.]]).astype(np.float32))
    weight = Tensor(np.array([[0.5, 0.5, 0.5, 0.5]]).astype(np.float32))
    expect = np.array([5.5, 6.0, 6.5, 7.0]).astype(np.float32)
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    lerp = NetLerp()
    output = lerp(start, end, weight)
    print(output)
    assert (output.asnumpy() == expect).all()


def test_lerp_grad():
    start = Tensor(np.array([[1., 2., 3., 4.]]).astype(np.float32))
    end = Tensor(np.array([[10., 10., 10., 10.]]).astype(np.float32))
    weight = Tensor(np.array([[0.5, 0.5, 0.5, 0.5]]).astype(np.float32))
    output_grad = Tensor(np.random.randn(1, 4).astype(np.float32))
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    grad_net = Grad(NetLerp())
    output = grad_net(start, end, weight, output_grad)
    print(output.asnumpy())