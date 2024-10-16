# Copyright 2024 Huawei Technologies Co., Ltd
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
""" test trace functions """

from tests.mark_utils import arg_mark
import mindspore as ms
from mindspore import jit_begin, jit_end, jit_trace


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_trace_1():
    """
    Feature: JIT trace function
    Description: JIT trace function
    Expectation: No exception
    """
    class TraceNet(ms.nn.Cell):
        def __init__(self):
            super(TraceNet, self).__init__()
            self.x = ms.Tensor(1)

        @jit_trace
        def construct(self, x, y):
            a = ms.Tensor(2)
            z = x + a
            z = z + self.x
            z = z * y
            return z

    trace_net = TraceNet()
    res = trace_net(ms.Tensor(1), ms.Tensor(3))
    assert res == 12
    res = trace_net(ms.Tensor(1), ms.Tensor(3))
    assert res == 12


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_trace_2():
    """
    Feature: JIT trace function
    Description: JIT trace function
    Expectation: No exception
    """
    class TraceNet(ms.nn.Cell):
        def __init__(self):
            super(TraceNet, self).__init__()
            self.x = ms.Tensor(1)

        @jit_trace
        def construct(self, x, y):
            a = ms.Tensor(2)
            z = x + a
            z = z + self.x
            z = z * y
            return x, y, z

    trace_net = TraceNet()
    res = trace_net(ms.Tensor(1), ms.Tensor(3))
    assert res == (1, 3, 12)
    res = trace_net(ms.Tensor(1), ms.Tensor(3))
    assert res == (1, 3, 12)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_trace_3():
    """
    Feature: JIT trace function
    Description: JIT trace function
    Expectation: No exception
    """
    @jit_trace
    def foo(x, y, z):
        return x + y + z

    res = foo(ms.Tensor(1), ms.Tensor(2), ms.Tensor(3))
    assert res == 6
    res = foo(ms.Tensor(1), ms.Tensor(2), ms.Tensor(3))
    assert res == 6


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_trace_4():
    """
    Feature: JIT trace function
    Description: JIT trace function
    Expectation: No exception
    """
    @jit_trace
    def foo(inputs):
        x, y, z = inputs
        return x + y + z

    inputs = ms.mutable([ms.Tensor(1), ms.Tensor(2), ms.Tensor(3)])
    res = foo(inputs)
    assert res == 6
    res = foo(inputs)
    assert res == 6


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_trace_5():
    """
    Feature: JIT trace function
    Description: JIT trace function
    Expectation: No exception
    """
    @jit_trace
    def foo(inputs):
        x, y, z = inputs
        return x, y, z, x + y + z

    inputs = ms.mutable([ms.Tensor(1), ms.Tensor(2), ms.Tensor(3)])
    res = foo(inputs)
    assert res == (1, 2, 3, 6)
    res = foo(inputs)
    assert res == (1, 2, 3, 6)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_trace_6():
    """
    Feature: JIT trace function
    Description: JIT trace function
    Expectation: No exception
    """
    @jit_trace
    def foo(inputs):
        x = ms.ops.addn(inputs)
        return x, inputs

    inputs = ms.mutable((ms.Tensor(1), ms.Tensor(2), ms.Tensor(3)))
    res = foo(inputs)
    assert res == (6, (1, 2, 3))
    res = foo(inputs)
    assert res == (6, (1, 2, 3))


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_trace_7():
    """
    Feature: JIT trace function
    Description: JIT trace function
    Expectation: No exception
    """
    @jit_trace
    def foo(inputs):
        x = ms.ops.addn(inputs)
        return x, inputs

    inputs = ms.mutable([ms.Tensor(1), ms.Tensor(2), ms.Tensor(3)])
    res = foo(inputs)
    assert res == (6, [1, 2, 3])
    res = foo(inputs)
    assert res == (6, [1, 2, 3])


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_trace_begin_end_1():
    """
    Feature: JIT trace function
    Description: JIT trace function
    Expectation: No exception
    """
    def foo(x, y, z):
        a = ms.Tensor(2)
        z = z + a
        jit_begin("__trace__jit_block__1__", x, y, z)
        z = z + x
        z = z * y
        z = jit_end(z)
        return z

    res = foo(ms.Tensor(1), ms.Tensor(2), ms.Tensor(3))
    assert res == 12
    res = foo(ms.Tensor(1), ms.Tensor(2), ms.Tensor(3))
    assert res == 12


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_trace_begin_end_2():
    """
    Feature: JIT trace function
    Description: JIT trace function
    Expectation: No exception
    """
    def foo(x, y, z):
        t = ms.Tensor(2)
        z = z + t
        jit_begin("__trace__jit_block__2__", x, y, z)
        a = z + x
        b = a * y
        a, b = jit_end(a, b)
        return a, b

    res = foo(ms.Tensor(1), ms.Tensor(2), ms.Tensor(3))
    assert res == (6, 12)
    res = foo(ms.Tensor(1), ms.Tensor(2), ms.Tensor(3))
    assert res == (6, 12)
