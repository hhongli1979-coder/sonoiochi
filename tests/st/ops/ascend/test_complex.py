# Copyright 2021 Huawei Technologies Co., Ltd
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
import mindspore.common.dtype as mstype
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P

context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

class NetComplex(nn.Cell):
    def __init__(self, x, dtype):
        super(Net, self).__init__()
        self.complex = P.Complex()
        self.real = real
        self.imag = imag
        self.dtype = dtype

    def construct(self):
        return self.complex(self.real, self.imag, self.dtype)

def test_net_f32():
    x = np.random.randn(3, 4).astype(np.float32)
    y = np.random.randn(3, 4).astype(np.float32)
    netcomplex = NetComplex()
    output = netcomplex(x, y)
    expect=x.asnumpy().complex()
    assert (output.asnumpy() == expect).all()  # 判断算子结果是否符合预期

def test_net_f64():
    x = np.random.randn(3, 4).astype(np.float64)
    y = np.random.randn(3, 4).astype(np.float64)
    netcomplex = NetComplex()
    output = netcomplex(x, y)
    expect = x.asnumpy().complex()
    assert (output.asnumpy() == expect).all()  # 判断算子结果是否符合预期
