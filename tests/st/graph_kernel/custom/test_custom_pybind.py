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

import numpy as np
import mindspore
from mindspore import ops
from tests.mark_utils import arg_mark


def random_input(shape, dtype):
    return np.array(np.random.randn(*shape), dtype=dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level2', card_mark='onecard', essential_mark='unessential')
def test_cpu_case1():
    """
    Feature: Custom op
    Description: cpu custom op in pynative mode
    Expectation: the result match with numpy result
    """
    class MyCell(mindspore.nn.Cell):
        def __init__(self):
            super(MyCell, self).__init__()
            self.mul = ops.Mul()
            my_ops = ops.CustomOpBuilder("custom_op_cpu", "aot_test_files/pybind_op_cpu.cpp", "CPU").load()
            self.op1 = my_ops.op1
            self.op2 = my_ops.op2
            self.op3 = my_ops.op3

        def construct(self, x, w):
            out = self.mul(x, w)
            ret1 = self.op1(out, out, 10)
            ret2 = self.op2(out, ret1, 3.5)
            ret3_0, ret3_1 = self.op3(ret2, ret1)
            return self.mul(ret3_0, ret3_1)

    def calc_np(x, w):
        out = x * w
        ret1 = (out + out) * np.array([10], dtype=np.int32)
        ret2 = (out - ret1) * np.array([3.5], dtype=np.float32)
        ret3_0 = ret2 + ret1
        ret3_1 = ret2 * ret1
        return ret3_0 * ret3_1
    shape = (4, 5)
    mindspore.context.set_context(mode=mindspore.PYNATIVE_MODE, device_target="CPU")
    net = MyCell()
    x = np.array(np.random.randn(*shape), dtype=np.float32)
    w = np.array(np.random.randn(*shape), dtype=np.float32)
    output = net(mindspore.tensor(x), mindspore.tensor(w))
    expect = calc_np(x, w)
    assert np.allclose(expect, output.asnumpy(), 0.0001, 0.0001)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level2', card_mark='onecard', essential_mark='unessential')
def test_cpu_case2():
    """
    Feature: Custom op
    Description: cpu custom op in pynative mode. only custom op
    Expectation: the result match with numpy result
    """
    class MyCell(mindspore.nn.Cell):
        def __init__(self):
            super(MyCell, self).__init__()
            my_ops = ops.CustomOpBuilder("custom_op_cpu", "aot_test_files/pybind_op_cpu.cpp", "CPU").load()
            self.op1 = my_ops.op1

        def construct(self, x, w):
            return self.op1(x, w, 10)

    def calc_np(x, w):
        return (x + w) * np.array([10], dtype=np.int32)
    shape = (4, 5)
    mindspore.context.set_context(mode=mindspore.PYNATIVE_MODE, device_target="CPU")
    net = MyCell()
    x = np.array(np.random.randn(*shape), dtype=np.float32)
    w = np.array(np.random.randn(*shape), dtype=np.float32)
    output = net(mindspore.tensor(x), mindspore.tensor(w))
    expect = calc_np(x, w)
    assert np.allclose(expect, output.asnumpy(), 0.0001, 0.0001)
