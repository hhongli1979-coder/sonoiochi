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


class ScatterAddNet(Cell):
    def __init__(self, input_x):
        super(ScatterAddNet, self).__init__()
        self.input_x = Parameter(input_x, name="para")
        self.scatter_add = op.ScatterAdd()

    def construct(self, indices, updates):
        self.scatter_add(self.input_x, indices, updates)
        return self.input_x


def test_scatter_add():
    input_x = Tensor(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), ms.float32)
    indices = Tensor(np.array([[0, 1], [1, 1]]), ms.int32)
    updates = Tensor(np.ones([2, 2, 3]), ms.float32)
    expect = Tensor(np.array([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]]), ms.float32)
    net = ScatterAddNet(input_x)
    out = net(indices, updates)
    np.testing.assert_almost_equal(out.asnumpy(), expect.asnumpy())


class ScatterSubNet(Cell):
    def __init__(self, input_x):
        super(ScatterSubNet, self).__init__()
        self.input_x = Parameter(input_x, name="para")
        self.scatter_sub = op.ScatterSub()

    def construct(self, indices, updates):
        self.scatter_sub(self.input_x, indices, updates)
        return self.input_x


def test_scatter_sub():
    input_x = Tensor(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]), ms.float32)
    indices = Tensor(np.array([[0, 1]]), ms.int32)
    updates = Tensor(np.array([[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]]), ms.float32)
    expect = Tensor(np.array([[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]), ms.float32)
    net = ScatterSubNet(input_x)
    out = net(indices, updates)
    np.testing.assert_almost_equal(out.asnumpy(), expect.asnumpy())


class ScatterMulNet(Cell):
    def __init__(self, input_x):
        super(ScatterMulNet, self).__init__()
        self.input_x = Parameter(input_x, name="para")
        self.scatter_mul = op.ScatterMul()

    def construct(self, indices, updates):
        self.scatter_mul(self.input_x, indices, updates)
        return self.input_x


def test_scatter_mul():
    input_x = Tensor(np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]), ms.float32)
    indices = Tensor(np.array([[0, 1]]), ms.int32)
    updates = Tensor(np.array([[[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]]), ms.float32)
    expect = Tensor(np.array([[2.0, 2.0, 2.0], [4.0, 4.0, 4.0]]), ms.float32)
    net = ScatterMulNet(input_x)
    out = net(indices, updates)
    np.testing.assert_almost_equal(out.asnumpy(), expect.asnumpy())


class ScatterDivNet(Cell):
    def __init__(self, input_x):
        super(ScatterDivNet, self).__init__()
        self.input_x = Parameter(input_x, name="para")
        self.scatter_div = op.ScatterDiv()

    def construct(self, indices, updates):
        self.scatter_div(self.input_x, indices, updates)
        return self.input_x


def test_scatter_div():
    input_x = Tensor(np.array([[6.0, 6.0, 6.0], [2.0, 2.0, 2.0]]), ms.float32)
    indices = Tensor(np.array([[0, 1]]), ms.int32)
    updates = Tensor(np.array([[[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]]), ms.float32)
    expect = Tensor(np.array([[3.0, 3.0, 3.0], [1.0, 1.0, 1.0]]), ms.float32)
    net = ScatterDivNet(input_x)
    out = net(indices, updates)
    np.testing.assert_almost_equal(out.asnumpy(), expect.asnumpy())


class ScatterMaxNet(Cell):
    def __init__(self, input_x):
        super(ScatterMaxNet, self).__init__()
        self.input_x = Parameter(input_x, name="para")
        self.scatter_max = op.ScatterMax()

    def construct(self, indices, updates):
        self.scatter_max(self.input_x, indices, updates)
        return self.input_x


def test_scatter_max():
    input_x = Tensor(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), ms.float32)
    indices = Tensor(np.array([[0, 0], [1, 1]]), ms.int32)
    updates = Tensor(np.ones([2, 2, 3]) * 88, ms.float32)
    expect = Tensor(np.array([[88.0, 88.0, 88.0], [88.0, 88.0, 88.0]]), ms.float32)
    net = ScatterMaxNet(input_x)
    out = net(indices, updates)
    np.testing.assert_almost_equal(out.asnumpy(), expect.asnumpy())


class ScatterMinNet(Cell):
    def __init__(self, input_x):
        super(ScatterMinNet, self).__init__()
        self.input_x = Parameter(input_x, name="para")
        self.scatter_min = op.ScatterMin()

    def construct(self, indices, updates):
        self.scatter_min(self.input_x, indices, updates)
        return self.input_x


def test_scatter_min():
    input_x = Tensor(np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]]), ms.float32)
    indices = Tensor(np.array([[0, 0], [1, 1]]), ms.int32)
    updates = Tensor(np.ones([2, 2, 3]), ms.float32)
    expect = Tensor(np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 0.0]]), ms.float32)
    net = ScatterMinNet(input_x)
    out = net(indices, updates)
    np.testing.assert_almost_equal(out.asnumpy(), expect.asnumpy())


class ScatterUpdateNet(Cell):
    def __init__(self, input_x):
        super(ScatterUpdateNet, self).__init__()
        self.input_x = Parameter(input_x, name="para")
        self.scatter_update = op.ScatterUpdate()

    def construct(self, indices, updates):
        self.scatter_update(self.input_x, indices, updates)
        return self.input_x


def test_scatter_update():
    input_x = Tensor(np.array([[-0.1, 0.3, 3.6], [0.4, 0.5, -3.2]]), ms.float32)
    indices = Tensor(np.array([[0, 0], [1, 1]]), ms.int32)
    updates = Tensor(np.array([[[1.0, 2.2, 1.0], [2.0, 1.2, 1.0]], [[2.0, 2.2, 1.0], [3.0, 1.2, 1.0]]]), ms.float32)
    expect = Tensor(np.array([[2.0, 1.2, 1.0], [3.0, 1.2, 1.0]]), ms.float32)
    net = ScatterUpdateNet(input_x)
    out = net(indices, updates)
    np.testing.assert_almost_equal(out.asnumpy(), expect.asnumpy())


class ScatterNdAddNet(Cell):
    def __init__(self, input_x):
        super(ScatterNdAddNet, self).__init__()
        self.input_x = Parameter(input_x, name="para")
        self.scatter_nd_add = op.ScatterNdAdd()

    def construct(self, indices, updates):
        self.scatter_nd_add(self.input_x, indices, updates)
        return self.input_x


def test_scatter_nd_add():
    input_x = Tensor(np.array([1, 2, 3, 4, 5, 6, 7, 8]), ms.float32)
    indices = Tensor(np.array([[2], [4], [1], [7]]), ms.int32)
    updates = Tensor(np.array([6, 7, 8, 9]), ms.float32)
    expect = Tensor(np.array([1, 10, 9, 4, 12, 6, 7, 17]), ms.float32)
    net = ScatterNdAddNet(input_x)
    out = net(indices, updates)
    np.testing.assert_almost_equal(out.asnumpy(), expect.asnumpy())


class ScatterNdSubNet(Cell):
    def __init__(self, input_x):
        super(ScatterNdSubNet, self).__init__()
        self.input_x = Parameter(input_x, name="para")
        self.scatter_nd_sub = op.ScatterNdSub()

    def construct(self, indices, updates):
        self.scatter_nd_sub(self.input_x, indices, updates)
        return self.input_x


def test_scatter_nd_sub():
    input_x = Tensor(np.array([1, 2, 3, 4, 5, 6, 7, 8]), ms.float32)
    indices = Tensor(np.array([[2], [4], [1], [7]]), ms.int32)
    updates = Tensor(np.array([6, 7, 8, 9]), ms.float32)
    expect = Tensor(np.array([1, -6, -3, 4, -2, 6, 7, -1]), ms.float32)
    net = ScatterNdSubNet(input_x)
    out = net(indices, updates)
    np.testing.assert_almost_equal(out.asnumpy(), expect.asnumpy())


class ScatterNdUpdateNet(Cell):
    def __init__(self, input_x):
        super(ScatterNdUpdateNet, self).__init__()
        self.input_x = Parameter(input_x, name="para")
        self.scatter_nd_update = op.ScatterNdUpdate()

    def construct(self, indices, updates):
        self.scatter_nd_update(self.input_x, indices, updates)
        return self.input_x


def test_scatter_nd_update():
    input_x = Tensor(np.array([[-0.1, 0.3, 3.6], [0.4, 0.5, -3.2]]), ms.float32)
    indices = Tensor(np.array([[0, 0], [1, 1]]), ms.int32)
    updates = Tensor(np.array([1.0, 2.2]), ms.float32)
    expect = Tensor(np.array([[1., 0.3, 3.6], [0.4, 2.2, -3.2]]), ms.float32)
    net = ScatterNdUpdateNet(input_x)
    out = net(indices, updates)
    np.testing.assert_almost_equal(out.asnumpy(), expect.asnumpy())
