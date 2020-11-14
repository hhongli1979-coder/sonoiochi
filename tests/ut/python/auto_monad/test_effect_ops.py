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
# ==============================================================================
import numpy as np
import mindspore as ms
import mindspore.ops.operations as op
from mindspore.nn import Cell
from mindspore import context, Tensor
from mindspore.common.parameter import Parameter
from mindspore import dtype

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

class AssignAddNet(Cell):
    def __init__(self, para):
        super(AssignAddNet, self).__init__()
        self.para = Parameter(para, name="para")
        self.assign_add = op.AssignAdd()

    def construct(self, value):
        self.assign_add(self.para, value)
        return self.para


def test_assign_add():
    x = Tensor(1, dtype=ms.int32)
    y = Tensor(2, dtype=ms.int32)
    expect = Tensor(3, dtype=ms.int32)
    net = AssignAddNet(x)
    out = net(y)
    np.testing.assert_array_equal(out.asnumpy(), expect.asnumpy())


class AssignAddNet2(Cell):
    def __init__(self, para):
        super(AssignAddNet2, self).__init__()
        self.para = Parameter(para, name="para")
        self.assign_add = op.AssignAdd()
        self.print = op.Print()

    def construct(self, value):
        out = self.para + value
        self.assign_add(self.para, value)
        value = value - 1
        return out, self.para, value


def test_assign_add_2():
    x = Tensor(1, dtype=ms.int32)
    y = Tensor(2, dtype=ms.int32)
    expect = Tensor(3, dtype=ms.int32)
    net = AssignAddNet2(x)
    out, new_x, new_y = net(y)
    np.testing.assert_array_equal(out.asnumpy(), expect.asnumpy())
    np.testing.assert_array_equal(new_x.asnumpy(), expect.asnumpy())
    np.testing.assert_array_equal(new_y.asnumpy(), x.asnumpy())


class AssignSubNet(Cell):
    def __init__(self, para):
        super(AssignSubNet, self).__init__()
        self.para = Parameter(para, name="para")
        self.assign_sub = op.AssignSub()

    def construct(self, value):
        self.assign_sub(self.para, value)
        return self.para


def test_assign_sub():
    x = Tensor(3, dtype=ms.int32)
    y = Tensor(2, dtype=ms.int32)
    expect = Tensor(1, dtype=ms.int32)
    net = AssignSubNet(x)
    out = net(y)
    np.testing.assert_array_equal(out.asnumpy(), expect.asnumpy())


class AssignSubNet2(Cell):
    def __init__(self, para):
        super(AssignSubNet2, self).__init__()
        self.para = Parameter(para, name="para")
        self.assign_sub = op.AssignSub()
        self.print = op.Print()

    def construct(self, value):
        out = self.para - value
        self.assign_sub(self.para, value)
        value = value - 1
        return out, self.para, value


def test_assign_sub_2():
    x = Tensor(3, dtype=ms.int32)
    y = Tensor(2, dtype=ms.int32)
    expect = Tensor(1, dtype=ms.int32)
    net = AssignSubNet2(x)
    out, new_x, new_y = net(y)
    np.testing.assert_array_equal(out.asnumpy(), expect.asnumpy())
    np.testing.assert_array_equal(new_x.asnumpy(), expect.asnumpy())
    np.testing.assert_array_equal(new_y.asnumpy(), expect.asnumpy())
