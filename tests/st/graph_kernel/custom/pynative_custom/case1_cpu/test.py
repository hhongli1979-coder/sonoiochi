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
from mindspore.common.api import _pynative_executor


class CpuOpBuilder(ops.CustomOpBuilder):
    OP_NAME = "custom_op_cpu"

    def __init__(self):
        super(CpuOpBuilder, self).__init__(self.OP_NAME)

    def sources(self):
        return ['custom_op_cpu.cpp']


class MyCell(mindspore.nn.Cell):
    def __init__(self):
        super(MyCell, self).__init__()
        self.mul = ops.Mul()
        op_builder = CpuOpBuilder()
        self.op1 = op_builder.load().op1
        self.op2 = op_builder.load().op2
        self.op3 = op_builder.load().op3

    def construct(self, x, w):
        out = self.mul(x, w)
        _pynative_executor.sync()
        out = out.stub_sync()
        ret1 = self.op1(out, out, 10)
        ret2 = self.op2(out, ret1, 3)
        ret3 = self.op3(ret2, ret1)
        return self.mul(ret3, ret3)


def random_input(shape, dtype):
    return np.array(np.random.randn(*shape), dtype=dtype)


def test_case1(shape_w, shape_x):
    net = MyCell()
    mindspore.context.set_context(mode=mindspore.PYNATIVE_MODE, device_target="CPU")
    x = random_input(shape_x, np.float32)
    w = random_input(shape_w, np.float32)
    print("x:\n", x)
    print("w:\n", w)
    x_ms = mindspore.tensor(x)
    w_ms = mindspore.tensor(w)

    actual = net(x_ms, w_ms)
    print(actual.asnumpy())
