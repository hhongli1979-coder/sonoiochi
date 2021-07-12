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

context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

class NetMaskedFill(nn.Cell):
    def __init__(self):
        super(NetMaskedFill, self).__init__()
        self.masked_fill = P.MaskedFill()

    def construct(self, input, mask, value):
        return self.masked_fill(input, mask, value)


class Grad(nn.Cell):
    def __init__(self, network):
        super(Grad, self).__init__()
        self.grad = GradOperation(get_all=True, sens_param=False)
        self.network = network

    def construct(self, input, mask, value):
        gout = self.grad(self.network)(input, mask, value)
        return gout


def test_masked_fill():
    input = Tensor(np.array([[1., 2., 3., 4.]]).astype(np.float16))
    mask = Tensor(np.array([[True, True, False, True]]))
    masked_fill = NetMaskedFill()
    output = masked_fill(input, mask, 0.0)
    expect = np.array([0.0, 0.0, 3.0, 0.0]).astype(np.float16)
    print(output)
    assert (output.asnumpy() == expect).all()


def test_masked_fill_grad():
    input = Tensor(np.array([[1., 2., 3., 4.]]).astype(np.float16))
    mask = Tensor(np.array([[True, True, False, True]]))
    value = Tensor(np.array([[0.0, 0.0, 0.0, 0.0]]).astype(np.float16))
    grad_net = Grad(NetMaskedFill())
    output = grad_net(input, mask, value)
    print(output)
