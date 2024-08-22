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
# ==============================================================================
import sys
import time
import pytest
import mindspore as ms
import mindspore.ops.operations as P
import mindspore.ops as ops
import mindspore.nn as nn

from mindspore import context, Tensor
from mindspore.common.parameter import Parameter
from capture import Capture, capture, check_output
from tests.mark_utils import arg_mark

context.set_context(mode=context.GRAPH_MODE)

class GradNet(nn.Cell):
    def __init__(self, net):
        super(GradNet, self).__init__()
        self.net = net
        self.grad_op = ops.GradOperation(get_all=True)

    def construct(self, x, y):
        out1 = self.net(x, y)
        gradient_function = self.grad_op(self.net)
        out2 = gradient_function(x, y)
        return out1, out2

@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_forward_bprop_has_no_side_effect():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net00(nn.Cell):
        def construct(self, x, y):
            return x + y

        def bprop(self, x, y, out, dout):
            dx = x + 1
            dy = y + 1
            return (dx, dy)


    x = Parameter(Tensor(1, dtype=ms.int32), name='para')
    y = ms.Tensor(2, dtype=ms.int32)
    out = GradNet(Net00())(x, y)
    assert out[0] == 3
    assert out[1] == (2, 3)
    assert x == 1


@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_forward_has_not_bprop_has_mem():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net01(nn.Cell):
        def __init__(self):
            super(Net01, self).__init__()
            self.assign = P.Assign()

        def construct(self, x, y):
            return x + y

        def bprop(self, x, y, out, dout):
            self.assign(x, 3)
            dx = x + 1
            dy = y + 1
            return (dx, dy)


    x = Parameter(Tensor(1, dtype=ms.int32), name='para')
    y = ms.Tensor(2, dtype=ms.int32)
    out = GradNet(Net01())(x, y)
    assert out[0] == 3
    assert out[1] == (4, 3)
    assert x == 3


@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_forward_has_not_bprop_has_io():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net02(nn.Cell):
        def construct(self, x, y):
            return x + y

        def bprop(self, x, y, out, dout):
            print(out)
            print(dout)
            dx = x + 1
            dy = y + 1
            return (dx, dy)

    cap = Capture()
    with capture(cap):
        x = Parameter(Tensor(1, dtype=ms.int32), name='para')
        y = ms.Tensor(2, dtype=ms.int32)
        out = GradNet(Net02())(x, y)
        assert out[0] == 3
        assert out[1] == (2, 3)
        assert x == 1
        sys.stdout.flush()
        time.sleep(0.1)

    patterns = {'Tensor(shape=[], dtype=Int32, value=3)\nTensor(shape=[], dtype=Int32, value=1)'}
    check_output(cap.output, patterns)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_forward_has_not_bprop_has_mem_io():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net03(nn.Cell):
        def __init__(self):
            super(Net03, self).__init__()
            self.assign = P.Assign()
        def construct(self, x, y):
            return x + y

        def bprop(self, x, y, out, dout):
            print(out)
            print(dout)
            self.assign(x, 4)
            dx = x + 1
            dy = y + 1
            return (dx, dy)

    cap = Capture()
    with capture(cap):
        x = Parameter(Tensor(1, dtype=ms.int32), name='para')
        y = ms.Tensor(2, dtype=ms.int32)
        out = GradNet(Net03())(x, y)
        assert out[0] == 3
        assert out[1] == (5, 3)
        assert x == 4
        sys.stdout.flush()
        time.sleep(0.1)

    patterns = {'Tensor(shape=[], dtype=Int32, value=3)\nTensor(shape=[], dtype=Int32, value=1)'}
    check_output(cap.output, patterns)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_forward_has_mem_bprop_has_not():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net10(nn.Cell):
        def __init__(self):
            super(Net10, self).__init__()
            self.assign_add = P.AssignAdd()

        def construct(self, x, y):
            self.assign_add(x, 3)
            return x + y

        def bprop(self, x, y, out, dout):
            dx = x + 1
            dy = y + 1
            return (dx, dy)


    x = Parameter(Tensor(1, dtype=ms.int32), name='para')
    y = ms.Tensor(2, dtype=ms.int32)
    out = GradNet(Net10())(x, y)
    assert out[0] == 6
    assert out[1] == (5, 3)
    assert x == 4


@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_forward_has_mem_bprop_has_mem():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net11(nn.Cell):
        def __init__(self):
            super(Net11, self).__init__()
            self.assign = P.Assign()
            self.assign_add = P.AssignAdd()

        def construct(self, x, y):
            self.assign(x, 3)
            return x + y

        def bprop(self, x, y, out, dout):
            self.assign_add(x, 2)
            dx = x + 1
            dy = y + 1
            return (dx, dy)


    x = Parameter(Tensor(1, dtype=ms.int32), name='para')
    y = ms.Tensor(2, dtype=ms.int32)
    out = GradNet(Net11())(x, y)
    assert out[0] == 5
    assert out[1] == (6, 3)
    assert x == 5


@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_forward_has_mem_bprop_has_io():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net12(nn.Cell):
        def __init__(self):
            super(Net12, self).__init__()
            self.assign = P.Assign()

        def construct(self, x, y):
            self.assign(x, 3)
            return x + y

        def bprop(self, x, y, out, dout):
            print(out)
            print(x)
            dx = x + 1
            dy = y + 1
            return (dx, dy)

    cap = Capture()
    with capture(cap):
        x = Parameter(Tensor(1, dtype=ms.int32), name='para')
        y = ms.Tensor(2, dtype=ms.int32)
        out = GradNet(Net12())(x, y)
        assert out[0] == 5
        assert out[1] == (4, 3)
        assert x == 3
        sys.stdout.flush()
        time.sleep(0.1)

    patterns = {'Tensor(shape=[], dtype=Int32, value=5)\nTensor(shape=[], dtype=Int32, value=3)'}
    check_output(cap.output, patterns)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_forward_has_mem_bprop_has_mem_io():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net13(nn.Cell):
        def __init__(self):
            super(Net13, self).__init__()
            self.assign = P.Assign()
            self.assign_add = P.AssignAdd()

        def construct(self, x, y):
            self.assign(x, 3)
            return x + y

        def bprop(self, x, y, out, dout):
            print(out)
            print(x)
            self.assign_add(x, 4)
            dx = x + 1
            dy = y + 1
            return (dx, dy)

    cap = Capture()
    with capture(cap):
        x = Parameter(Tensor(1, dtype=ms.int32), name='para')
        y = ms.Tensor(2, dtype=ms.int32)
        out = GradNet(Net13())(x, y)
        assert out[0] == 5
        assert out[1] == (8, 3)
        assert x == 7
        sys.stdout.flush()
        time.sleep(0.1)

    patterns = {'Tensor(shape=[], dtype=Int32, value=5)\nTensor(shape=[], dtype=Int32, value=3)'}
    check_output(cap.output, patterns)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_forward_has_io_bprop_has_not():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net20(nn.Cell):
        def construct(self, x, y):
            print(x)
            return x + y

        def bprop(self, x, y, out, dout):
            dx = x + 1
            dy = y + 1
            return (dx, dy)

    cap = Capture()
    with capture(cap):
        x = Parameter(Tensor(1, dtype=ms.int32), name='para')
        y = ms.Tensor(2, dtype=ms.int32)
        out = GradNet(Net20())(x, y)
        assert out[0] == 3
        assert out[1] == (2, 3)
        assert x == 1
        sys.stdout.flush()
        time.sleep(0.1)

    patterns = {'Tensor(shape=[], dtype=Int32, value=1)'}
    check_output(cap.output, patterns)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_forward_has_io_bprop_has_mem():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net21(nn.Cell):
        def __init__(self):
            super(Net21, self).__init__()
            self.assign_add = P.AssignAdd()

        def construct(self, x, y):
            print(x)
            return x + y

        def bprop(self, x, y, out, dout):
            self.assign_add(x, 3)
            dx = x + 1
            dy = y + 1
            return (dx, dy)

    cap = Capture()
    with capture(cap):
        x = Parameter(Tensor(1, dtype=ms.int32), name='para')
        y = ms.Tensor(2, dtype=ms.int32)
        out = GradNet(Net21())(x, y)
        assert out[0] == 3
        assert out[1] == (5, 3)
        assert x == 4
        sys.stdout.flush()
        time.sleep(0.1)

    patterns = {'Tensor(shape=[], dtype=Int32, value=1)'}
    check_output(cap.output, patterns)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_forward_has_io_bprop_has_io():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net22(nn.Cell):
        def construct(self, x, y):
            print(x)
            return x + y

        def bprop(self, x, y, out, dout):
            print(y)
            dx = x + 1
            dy = y + 1
            return (dx, dy)

    cap = Capture()
    with capture(cap):
        x = Parameter(Tensor(1, dtype=ms.int32), name='para')
        y = ms.Tensor(2, dtype=ms.int32)
        out = GradNet(Net22())(x, y)
        assert out[0] == 3
        assert out[1] == (2, 3)
        assert x == 1
        sys.stdout.flush()
        time.sleep(0.1)

    patterns = {'Tensor(shape=[], dtype=Int32, value=1)\nTensor(shape=[], dtype=Int32, value=2)'}
    check_output(cap.output, patterns)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_forward_has_io_bprop_has_mem_io():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net23(nn.Cell):
        def __init__(self):
            super(Net23, self).__init__()
            self.assign_add = P.AssignAdd()

        def construct(self, x, y):
            print(x)
            return x + y

        def bprop(self, x, y, out, dout):
            print(y)
            self.assign_add(x, 2)
            print(x)
            dx = x + 1
            dy = y + 1
            return (dx, dy)

    cap = Capture()
    with capture(cap):
        x = Parameter(Tensor(1, dtype=ms.int32), name='para')
        y = ms.Tensor(2, dtype=ms.int32)
        out = GradNet(Net23())(x, y)
        assert out[0] == 3
        assert out[1] == (4, 3)
        assert x == 3
        sys.stdout.flush()
        time.sleep(0.1)

    patterns = {'Tensor(shape=[], dtype=Int32, value=1)\nTensor(shape=[], dtype=Int32, value=2)\n'
                'Tensor(shape=[], dtype=Int32, value=3)'}
    check_output(cap.output, patterns)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_forward_has_mem_io_bprop_has_not():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net30(nn.Cell):
        def __init__(self):
            super(Net30, self).__init__()
            self.assign = P.Assign()

        def construct(self, x, y):
            print(x)
            self.assign(x, 3)
            print(x)
            return x + y

        def bprop(self, x, y, out, dout):
            dx = x + 1
            dy = y + 1
            return (dx, dy)

    cap = Capture()
    with capture(cap):
        x = Parameter(Tensor(1, dtype=ms.int32), name='para')
        y = ms.Tensor(2, dtype=ms.int32)
        out = GradNet(Net30())(x, y)
        assert out[0] == 5
        assert out[1] == (4, 3)
        assert x == 3
        sys.stdout.flush()
        time.sleep(0.1)

    patterns = {'Tensor(shape=[], dtype=Int32, value=1)\nTensor(shape=[], dtype=Int32, value=3)'}
    check_output(cap.output, patterns)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_forward_has_mem_io_bprop_has_mem():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net31(nn.Cell):
        def __init__(self):
            super(Net31, self).__init__()
            self.assign = P.Assign()
            self.assign_add = P.AssignAdd()

        def construct(self, x, y):
            print(x)
            self.assign(x, 3)
            print(x)
            return x + y

        def bprop(self, x, y, out, dout):
            self.assign_add(x, 1)
            dx = x + 1
            dy = y + 1
            return (dx, dy)

    cap = Capture()
    with capture(cap):
        x = Parameter(Tensor(1, dtype=ms.int32), name='para')
        y = ms.Tensor(2, dtype=ms.int32)
        out = GradNet(Net31())(x, y)
        assert out[0] == 5
        assert out[1] == (5, 3)
        assert x == 4
        sys.stdout.flush()
        time.sleep(0.1)

    patterns = {'Tensor(shape=[], dtype=Int32, value=1)\nTensor(shape=[], dtype=Int32, value=3)'}
    check_output(cap.output, patterns)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_forward_has_mem_io_bprop_has_io():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net32(nn.Cell):
        def __init__(self):
            super(Net32, self).__init__()
            self.assign = P.Assign()

        def construct(self, x, y):
            print(x)
            self.assign(x, 3)
            print(x)
            return x + y

        def bprop(self, x, y, out, dout):
            print(x)
            dx = x + 1
            dy = y + 1
            return (dx, dy)

    cap = Capture()
    with capture(cap):
        x = Parameter(Tensor(1, dtype=ms.int32), name='para')
        y = ms.Tensor(2, dtype=ms.int32)
        out = GradNet(Net32())(x, y)
        assert out[0] == 5
        assert out[1] == (4, 3)
        assert x == 3
        sys.stdout.flush()
        time.sleep(0.1)

    patterns = {'Tensor(shape=[], dtype=Int32, value=1)\nTensor(shape=[], dtype=Int32, value=3)\n'
                'Tensor(shape=[], dtype=Int32, value=3)'}
    check_output(cap.output, patterns)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_forward_has_mem_io_bprop_has_mem_io():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net33(nn.Cell):
        def __init__(self):
            super(Net33, self).__init__()
            self.assign = P.Assign()
            self.assign_add = P.AssignAdd()

        def construct(self, x, y):
            print(x)
            self.assign(x, 3)
            print(x)
            return x + y

        def bprop(self, x, y, out, dout):
            print(x)
            self.assign_add(x, 2)
            print(x)
            dx = x + 1
            dy = y + 1
            return (dx, dy)

    cap = Capture()
    with capture(cap):
        x = Parameter(Tensor(1, dtype=ms.int32), name='para')
        y = ms.Tensor(2, dtype=ms.int32)
        out = GradNet(Net33())(x, y)
        assert out[0] == 5
        assert out[1] == (6, 3)
        assert x == 5
        sys.stdout.flush()
        time.sleep(0.1)

    patterns = {'Tensor(shape=[], dtype=Int32, value=1)\nTensor(shape=[], dtype=Int32, value=3)\n'
                'Tensor(shape=[], dtype=Int32, value=3)\nTensor(shape=[], dtype=Int32, value=5)'}
    check_output(cap.output, patterns)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skip(reason="unsupported")
def test_bprop_assign_func_isolated_node():
    """
    Feature: Support side effect node in custom bprop.
    Description: Support side effect node in custom bprop.
    Expectation: No exception.
    """

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.assign = P.Assign()
            self.assign_add = P.AssignAdd()

        def construct(self, x, y):
            self.assign(x, 3)
            return x + y

        def bprop(self, x, y, out, dout):
            self.assign_add(x, y)
            dx = x + 1
            dy = y + 1
            return (dx, dy)

    class GradTestNet(nn.Cell):
        def __init__(self, net):
            super(GradTestNet, self).__init__()
            self.net = net
            self.grad_op = ops.GradOperation(get_all=True)

        def construct(self, x, y):
            out = self.net(x, y)
            gradient_function = self.grad_op(self.net)
            gradient_function(x, y)
            return out, x

    x = Parameter(Tensor(1, dtype=ms.int32), name='para')
    y = ms.Tensor(2, dtype=ms.int32)
    out = GradTestNet(Net())(x, y)
    assert out[0] == 5
    assert out[1] == 5
