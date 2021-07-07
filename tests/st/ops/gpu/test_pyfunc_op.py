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
""" test loss """
from mindspore.ops.operations.comm_ops import PyFunc
import numpy as np
import pytest

import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.context as context

def func_single_output(x1, x2):
    return np.subtract(x1, x2)

class PyFuncNet(nn.Cell):
    def __init__(self, fn, in_types, in_shapes, out_types, out_shapes):
        super(PyFuncNet, self).__init__()
        self.func = P.PyFunc(fn, in_types, in_shapes, out_types, out_shapes)
        self.relu = P.ReLU()

    def construct(self, x1, x2):
        y, _ = self.func((x1, x2))
        return self.relu(y)


def test_pyfunc_single_output():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU', save_graphs=True)
    shape = (40, 40)
    type = ms.float32

    np.random.seed(42)
    x1 = np.random.rand(*shape).astype(np.float32)
    x2 = np.random.rand(*shape).astype(np.float32)
    expect = func_single_output(x1, x2)
    expect = P.ReLU()(Tensor(expect))

    net = PyFuncNet(func_single_output, [type, type], [shape, shape], [type], [shape])
    y = net(Tensor(x1), Tensor(x2))

    assert np.allclose(y.asnumpy(), expect.asnumpy())


def func_multi_output(x1, x2):
    return (x1 + x2), (x1 - x2)


def test_pyfunc_multi_output():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU', save_graphs=True)
    shape = (40, 40)
    type = ms.float32

    np.random.seed(42)
    x1 = np.random.rand(*shape).astype(np.float32)
    x2 = np.random.rand(*shape).astype(np.float32)
    expect = func_multi_output(x1, x2)

    net = P.PyFunc(func_multi_output, [type, type], [shape, shape], [type, type], [shape, shape])
    y = net(Tensor(x1), Tensor(x2))

    assert np.allclose(y[0].asnumpy(), expect[0])
    assert np.allclose(y[1].asnumpy(), expect[1])


y = np.random.rand(40, 40).astype(np.float32)
def func_no_output(x):
    global y
    y = x

def test_pyfunc_no_output():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU', save_graphs=True)
    shape = (40, 40)
    type = ms.float32

    np.random.seed(42)
    x = np.random.rand(*shape).astype(np.float32)

    net = P.PyFunc(func_no_output, [type], [shape], [], [])
    z = net((Tensor(x)))

    assert np.allclose(y, x)


def func_no_input():
    shape = (40, 40)
    np.random.seed(42)
    x1 = np.random.rand(*shape).astype(np.float32)
    x2 = np.random.rand(*shape).astype(np.float32)
    return x1 + x2

def test_pyfunc_no_input():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU', save_graphs=True)
    shape = (40, 40)
    type = ms.float32

    np.random.seed(42)
    x1 = np.random.rand(*shape).astype(np.float32)
    x2 = np.random.rand(*shape).astype(np.float32)
    expect = func_no_input()

    net = P.PyFunc(func_no_input, [], [], [type], [shape])
    y = net()

    assert np.allclose(y[0].asnumpy(), expect)


class Custom():
    def __init__(self):
        pass

    def increase(self, x):
        return x + 1


class PyFuncNet(nn.Cell):
    def __init__(self, fn, in_types, in_shapes, out_types, out_shapes):
        super(PyFuncNet, self).__init__()
        self.func = P.PyFunc(fn, in_types, in_shapes, out_types, out_shapes)
        self.relu = P.ReLU()

    def construct(self, x1, x2):
        y, _ = self.func((x1, x2))
        return self.relu(y)


def test_pyfunc_class_method():
    instance = Custom()
    op = P.PyFunc(instance.increase, [ms.int64], [(1,)], [ms.int64], [(1,)])
    for i in range(5):
      x = np.array([i])
      y = op((Tensor(x)))
      assert np.allclose(y[0].asnumpy(), i + 1)
