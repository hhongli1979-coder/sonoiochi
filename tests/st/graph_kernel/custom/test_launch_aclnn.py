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


def calc_np(x, w):
    out = x * w
    return out * x


@arg_mark(plat_marks=['platform_ascend'], level_mark='level2', card_mark='onecard', essential_mark='essential')
def test_launch_aclnn_multi():
    """
    Feature: Custom op
    Description: ascend custom op in pynative mode
    Expectation: the result match with numpy result
    """

    class MyCell(mindspore.nn.Cell):
        def __init__(self):
            super(MyCell, self).__init__()
            self.mul = ops.Mul()
            my_ops = ops.CustomOpBuilder("custom_op_ascend", "aot_test_files/mul_ascendc.cpp", "Ascend").load()
            self.custom_mul = my_ops.custom_mul

        def construct(self, x, w):
            out = self.mul(x, w)
            return self.custom_mul(out, x)

    shape = (4, 5)
    net = MyCell()
    mindspore.context.set_context(mode=mindspore.PYNATIVE_MODE, device_target="Ascend")
    x = random_input(shape, np.float32)
    w = random_input(shape, np.float32)
    x_ms = mindspore.tensor(x)
    w_ms = mindspore.tensor(w)
    output = net(x_ms, w_ms)
    expect = calc_np(x, w)
    assert np.allclose(expect, output.asnumpy(), 0.0001, 0.0001)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level2', card_mark='onecard', essential_mark='essential')
def test_launch_aclnn():
    """
    Feature: Custom op
    Description: ascend custom op in pynative mode
    Expectation: the result match with numpy result
    """

    class MyCell(mindspore.nn.Cell):
        def __init__(self):
            super(MyCell, self).__init__()
            my_ops = ops.CustomOpBuilder("custom_op_ascend", "aot_test_files/mul_ascendc.cpp", "Ascend").load()
            self.custom_mul = my_ops.custom_mul

        def construct(self, x, w):
            return self.custom_mul(x, w)

    shape = (4, 5)
    net = MyCell()
    mindspore.context.set_context(mode=mindspore.PYNATIVE_MODE, device_target="Ascend")
    x = random_input(shape, np.float32)
    w = random_input(shape, np.float32)
    x_ms = mindspore.tensor(x)
    w_ms = mindspore.tensor(w)
    output = net(x_ms, w_ms)
    expect = w * x
    assert np.allclose(expect, output.asnumpy(), 0.0001, 0.0001)
