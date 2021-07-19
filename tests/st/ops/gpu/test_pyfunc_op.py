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
from functools import partial
import numpy as np
import pytest

import mindspore as ms
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P


def func_single_output(x1, x2):
    return np.subtract(x1, x2)

class PyFuncNet(nn.Cell):
    def __init__(self, fn, in_types, in_shapes, out_types, out_shapes):
        super().__init__()
        self.func = P.PyFunc(fn, in_types, in_shapes, out_types, out_shapes)
        self.relu = P.ReLU()

    def construct(self, x1, x2):
        x, _ = self.func((x1, x2))
        return self.relu(x)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_pyfunc_single_output():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU', save_graphs=True)
    shape = (40, 40)
    dtype = ms.float32

    np.random.seed(42)
    x1 = np.random.rand(*shape).astype(np.float32)
    x2 = np.random.rand(*shape).astype(np.float32)
    expect = func_single_output(x1, x2)
    expect = P.ReLU()(Tensor(expect))

    net = PyFuncNet(func_single_output, [dtype, dtype], [shape, shape], [dtype], [shape])
    x = net(Tensor(x1), Tensor(x2))

    assert np.allclose(x.asnumpy(), expect.asnumpy())


def func_multi_output(x1, x2):
    return (x1 + x2), (x1 - x2)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_pyfunc_multi_output():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU', save_graphs=True)
    shape = (40, 40)
    dtype = ms.float32

    np.random.seed(42)
    x1 = np.random.rand(*shape).astype(np.float32)
    x2 = np.random.rand(*shape).astype(np.float32)
    expect = func_multi_output(x1, x2)

    net = P.PyFunc(func_multi_output, [dtype, dtype], [shape, shape], [dtype, dtype], [shape, shape])
    x = net(Tensor(x1), Tensor(x2))

    assert np.allclose(x[0].asnumpy(), expect[0])
    assert np.allclose(x[1].asnumpy(), expect[1])


y = np.random.rand(40, 40).astype(np.float32)
def func_no_output(x):
    global y
    y = x


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_pyfunc_no_output():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU', save_graphs=True)
    shape = (40, 40)
    dtype = ms.float32

    np.random.seed(42)
    x = np.random.rand(*shape).astype(np.float32)

    net = P.PyFunc(func_no_output, [dtype], [shape], [], [])
    _ = net((Tensor(x)))

    global y
    assert np.allclose(y, x)


def func_no_input():
    shape = (40, 40)
    np.random.seed(42)
    x1 = np.random.rand(*shape).astype(np.float32)
    x2 = np.random.rand(*shape).astype(np.float32)
    return x1 + x2


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_pyfunc_no_input():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU', save_graphs=True)
    shape = (40, 40)
    dtype = ms.float32

    expect = func_no_input()
    net = P.PyFunc(func_no_input, [], [], [dtype], [shape])
    x = net()

    assert np.allclose(x[0].asnumpy(), expect)


class Custom():
    def __init__(self):
        pass

    def increase(self, x):
        return x + 1


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_pyfunc_class_method():
    instance = Custom()
    op = P.PyFunc(instance.increase, [ms.int64], [(1,)], [ms.int64], [(1,)])
    for i in range(5):
        x = np.array([i])
        z = op((Tensor(x)))
        assert np.allclose(z[0].asnumpy(), i + 1)


import gym
from functools import partial

class Environment(nn.Cell):
    def __init__(self, name):
        super().__init__()
        self.env = gym.make(name)

    def reset(self):
        return self.env.reset()

    def step(self, action):
        s, r, d, _ = self.env.step(action)
        return s, r, d

class Net(nn.Cell):
    def __init__(self):
        super().__init__()
        env = partial(Environment, 'CartPole-v1')
        self.creator = P.PyClassCreate(env)
        self.reset = P.PyClassMethod('reset', [], [], [ms.float32,], [(4,),])
        self.step = P.PyClassMethod('step', [ms.int32,], [(),], [ms.float32, ms.float32, ms.bool_], [(4,),(),()])

    def construct(self, action):
        handle = self.creator()
        s = self.reset(handle)
        s, r, d = self.step(handle, action)
        return s, r, d

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_class():
    net = Net()
    action = np.array([1,]).astype(np.int32)
    s, r, d = net(Tensor(action))
    print("===============", s, r, d)