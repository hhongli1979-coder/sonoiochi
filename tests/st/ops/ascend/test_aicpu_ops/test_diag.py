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

import mindspore
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.common import dtype as mstype
from mindspore.ops import operations as P


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.diag = P.Diag()

    def construct(self, x):
        return self.diag(x)


def test_float16():
    # generate input data
    np.random.seed(2341)
    x_in = np.random.rand(5).astype(np.float16)
    tp = mstype.float16
    inp_tensor = Tensor(x_in, tp)

    # caculate expected data
    expected = np.zeros((5, 5))
    for i in range(5):
        expected[i][i] = x_in[i]
    
    net = Net()
    output = net(inp_tensor)

    # check
    print("\n=================DATA TYPE: float16=================\n")
    print("\n+++ input: \n")
    print(x_in)
    print("\n+++ expected: \n")
    print(expected)
    print("\n+++ result: \n")
    print(output.asnumpy())

    assert np.array_equal(output.asnumpy(), expected)

def test_float32():
    # generate input data
    np.random.seed(2341)
    x_in = np.random.rand(5).astype(np.float32)
    tp = mstype.float32
    inp_tensor = Tensor(x_in, tp)

    # caculate expected data
    expected = np.zeros((5, 5))
    for i in range(5):
        expected[i][i] = x_in[i]
    
    net = Net()
    output = net(inp_tensor)

    # check
    print("\n=================DATA TYPE: float32=================\n")
    print("\n+++ input: \n")
    print(x_in)
    print("\n+++ expected: \n")
    print(expected)
    print("\n+++ result: \n")
    print(output.asnumpy())

def test_float64():
    # generate input data
    np.random.seed(2341)
    x_in = np.random.rand(5).astype(np.float64)
    tp = mstype.float64
    inp_tensor = Tensor(x_in, tp)

    # caculate expected data
    expected = np.zeros((5, 5))
    for i in range(5):
        expected[i][i] = x_in[i]
    
    net = Net()
    output = net(inp_tensor)

    # check
    print("\n=================DATA TYPE: float64=================\n")
    print("\n+++ input: \n")
    print(x_in)
    print("\n+++ expected: \n")
    print(expected)
    print("\n+++ result: \n")
    print(output.asnumpy())

    assert np.array_equal(output.asnumpy(), expected)

def test_int32():
    # generate input data
    np.random.seed(2341)
    x_in = np.random.rand(5).astype(np.int32)
    tp = mstype.int32
    inp_tensor = Tensor(x_in, tp)

    # caculate expected data
    expected = np.zeros((5, 5))
    for i in range(5):
        expected[i][i] = x_in[i]
    
    net = Net()
    output = net(inp_tensor)

    # check
    print("\n=================DATA TYPE: int32=================\n")
    print("\n+++ input: \n")
    print(x_in)
    print("\n+++ expected: \n")
    print(expected)
    print("\n+++ result: \n")
    print(output.asnumpy())

    assert np.array_equal(output.asnumpy(), expected)


def test_int64():
    # generate input data
    np.random.seed(2341)
    x_in = np.random.rand(5).astype(np.int64)
    tp = mstype.int64
    inp_tensor = Tensor(x_in, tp)

    # caculate expected data
    expected = np.zeros((5, 5))
    for i in range(5):
        expected[i][i] = x_in[i]
    
    net = Net()
    output = net(inp_tensor)

    # check
    print("\n=================DATA TYPE: int64=================\n")
    print("\n+++ input: \n")
    print(x_in)
    print("\n+++ expected: \n")
    print(expected)
    print("\n+++ result: \n")
    print(output.asnumpy())

    assert np.array_equal(output.asnumpy(), expected)


def test_complex64():
    # generate input data
    np.random.seed(2345)
    x_in = np.random.rand(10).astype(np.float32)
    x_in_real = x_in[0 : 4]
    x_in_img = x_in[5 : 9]
    x_inp = []
    for i in range(5):
        x_inp.append(complex(x_in_real[i], x_in_img[i]))
    
    tp = mstype.complex64
    inp_tensor = Tensor(x_inp, tp)

    expected = np.zeros((5, 5))
    for i in range(5):
        expected[i][i] = x_inp[i]
    

    net = Net()
    output = net(inp_tensor)
    
    # check
    print("\n=================DATA TYPE: complex64=================\n")
    print("\n+++ input: \n")
    print(inp_tensor)
    print("\n+++ expected: \n")
    print(expected)
    print("\n+++ result: \n")
    print(output.asnumpy())

    assert np.array_equal(output.asnumpy(), expected)


def test_complex128():
    # generate input data
    np.random.seed(2345)
    x_in = np.random.rand(10).astype(np.float64)
    x_in_real = x_in[0 : 4]
    x_in_img = x_in[5 : 9]
    x_inp = []
    for i in range(5):
        x_inp.append(complex(x_in_real[i], x_in_img[i]))
    
    tp = mstype.complex64
    inp_tensor = Tensor(x_inp, tp)

    expected = np.zeros((5, 5))
    for i in range(5):
        expected[i][i] = x_inp[i]
    

    net = Net()
    output = net(inp_tensor)
    
    # check
    print("\n=================DATA TYPE: complex128=================\n")
    print("\n+++ input: \n")
    print(inp_tensor)
    print("\n+++ expected: \n")
    print(expected)
    print("\n+++ result: \n")
    print(output.asnumpy())

    assert np.array_equal(output.asnumpy(), expected)
