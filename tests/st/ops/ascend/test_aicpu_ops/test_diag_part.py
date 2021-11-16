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
import pytest

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.common import dtype as mstype
from mindspore.ops import operations as P

class DiagPartNet(nn.Cell):
    def __init__(self):
        super(DiagPartNet, self).__init__()
        self.diag_part = P.DiagPart()

    def construct(self, x):
        return self.diag_part(x)

def test_real(size, type, scaling):
    # generate input data
    np.random.seed(2341)
    expected = scaling * np.random.rand(size)
    tp = mstype.float32
    if type == 0:   
        tp = mstype.float16
    elif type == 1:
        tp = mstype.float32
    elif type == 2:
        tp = mstype.float64
    elif type == 3:
        tp = mstype.int32
    elif type == 4:
        tp = mstype.int64
    else:
        tp = mstype.float32

    x_in = np.zeros(size)
    for i in range(size):
        x_in[i] = expected[i][i]
    inp_tensor = Tensor(x_in, tp)
    
    net = DiagPartNet()
    output = net(inp_tensor)

    # check
    print(x_in)
    print(expected)
    print(output.asnumpy())

    assert np.array_equal(output.asnumpy(), expected)


def test_complex(size, type, scaling_real, scaling_img):
    np.random.seed(2345)
    x_in = np.random.rand(size + size)
    x_in_real = scaling_real * x_in[0 : size - 1]
    x_in_img = scaling_img * x_in[size : size + size - 1]
    expected = []
    for i in range(size):
        expected.append(complex(x_in_real[i], x_in_img[i]))
    tp = np.complex64 if type == 0  else  np.complex128
    inp_tensor = Tensor(expected, tp)

    inp = np.zeros((size, size))
    for i in range(size):
        inp[i][i] = expected[i]

    tp = mstype.complex64 if type == 0  else  mstype.complex128
    inp_tensor = Tensor(inp, tp)

    net = DiagPartNet()
    output = net(inp_tensor)

    print(inp)
    print(expected)
    print(output.asnumpy())

    assert np.array_equal(output.asnumpy(), expected)


def test_diag_alltype():
    # size = [1, 2, 10, 100, 1000]
    # scaling = [0.1, 1, 10, 100, 1000]

    size = 5
    scaling = 1
    for i in range(4):
        print("============size is "+size+", scaling is "+scaling+" and type is "+ i +"===========")
        test_real(size, i, scaling)
    for i in range(2):
        print("============size is "+size+", scaling is "+scaling+" and type is "+ i +"===========")
        test_complex(size, i, scaling)
