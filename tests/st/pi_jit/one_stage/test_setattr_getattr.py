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
"""Test pijit setattr and getattr with operations"""
import pytest
import numpy as np
import mindspore.nn as nn
from mindspore import ops
from mindspore import Tensor
from mindspore import context
from mindspore.common.api import jit
from tests.mark_utils import arg_mark
from mindspore._c_expression import get_code_extra


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_with_tensor():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.attr = 1

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x):
            self.attr = x
            return self.attr

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    ret = net(a)
    assert np.all(ret.asnumpy() == np.array([1, 2, 3]))
    assert np.all(net.attr.asnumpy() == np.array([1, 2, 3]))
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_with_tensor_2():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.attr = 1

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x):
            self.attr = x
            m = self.attr
            self.attr = x + 1
            n = self.attr
            return n - m

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    ret = net(a)
    assert np.all(ret.asnumpy() == np.array([1, 1, 1]))
    assert np.all(net.attr.asnumpy() == np.array([2, 3, 4]))
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_with_tensor_in_subgraph():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    def setattr_func(obj, value):
        obj.attr = value

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.attr = 1

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x):
            setattr_func(self, x)
            return self.attr

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    ret = net(a)
    assert np.all(ret.asnumpy() == np.array([1, 2, 3]))
    assert np.all(net.attr.asnumpy() == np.array([1, 2, 3]))
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_with_tensor_in_subgraph_2():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    def getattr_func(obj):
        return obj.attr

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.attr = 1

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x):
            self.attr = x
            return getattr_func(self)

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    ret = net(a)
    assert np.all(ret.asnumpy() == np.array([1, 2, 3]))
    assert np.all(net.attr.asnumpy() == np.array([1, 2, 3]))
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_with_tensor_in_subgraph_3():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    def setattr_func(obj, value):
        obj.attr = value

    def getattr_func(obj):
        return obj.attr

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.attr = 1

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x):
            setattr_func(self, x)
            return getattr_func(self)

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    ret = net(a)
    assert np.all(ret.asnumpy() == np.array([1, 2, 3]))
    assert np.all(net.attr.asnumpy() == np.array([1, 2, 3]))
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_with_constant_tensor():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.a = Tensor([1, 2, 3])

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x):
            self.attr = self.a
            return self.attr + x

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    ret = net(a)
    assert np.all(ret.asnumpy() == np.array([2, 4, 6]))
    assert np.all(net.attr.asnumpy() == np.array([1, 2, 3]))
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_with_constant_scalar():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x):
            self.attr = 1
            return self.attr + x

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    ret = net(a)
    assert np.all(ret.asnumpy() == np.array([2, 3, 4]))
    assert net.attr == 1
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@pytest.mark.skip(reason="Constant tuple convert to tensor incorrectly")
@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_with_tuple():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x):
            self.attr = (1, 2, 3, 4)
            return self.attr[0] + x

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    ret = net(a)
    assert np.all(ret.asnumpy() == np.array([2, 3, 4]))
    assert net.attr == (1, 2, 3, 4)
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_with_tuple_2():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x):
            self.attr = (x, x+1, x+1, x+1)
            return self.attr[0] + x

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    ret = net(a)
    assert np.all(ret.asnumpy() == np.array([2, 4, 6]))
    assert isinstance(net.attr, tuple)
    assert len(net.attr) == 4
    assert np.all(net.attr[0].asnumpy() == np.array([1, 2, 3]))
    assert np.all(net.attr[1].asnumpy() == np.array([2, 3, 4]))
    assert np.all(net.attr[2].asnumpy() == np.array([2, 3, 4]))
    assert np.all(net.attr[3].asnumpy() == np.array([2, 3, 4]))
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@pytest.mark.skip(reason="Constant tuple convert to tensor incorrectly")
@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_with_list():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x):
            self.attr = [1, 2, 3, 4]
            return self.attr[0] + x

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    ret = net(a)
    assert np.all(ret.asnumpy() == np.array([2, 3, 4]))
    assert net.attr == (1, 2, 3, 4)
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_with_list_2():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x):
            self.attr = [x, x+1, x+1, x+1]
            return self.attr[0] + x

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    ret = net(a)
    assert np.all(ret.asnumpy() == np.array([2, 4, 6]))
    assert isinstance(net.attr, list)
    assert len(net.attr) == 4
    assert np.all(net.attr[0].asnumpy() == np.array([1, 2, 3]))
    assert np.all(net.attr[1].asnumpy() == np.array([2, 3, 4]))
    assert np.all(net.attr[2].asnumpy() == np.array([2, 3, 4]))
    assert np.all(net.attr[3].asnumpy() == np.array([2, 3, 4]))
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_with_none():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.attr = 1

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x):
            self.attr = None
            return x + 1

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    net(a)
    assert net.attr is None
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_with_string():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.attr = 1

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x):
            self.attr = "aaa"
            return x + 1

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    net(a)
    assert net.attr == "aaa"
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_check_for_outer_object():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.attr = 1

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x):
            m = [self, 1, 2]
            m[0].attr = "aaa"
            return x + 1

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    net(a)
    assert net.attr == "aaa"
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_getattr_grad_with_tensor():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.attr = 1

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x):
            self.attr = x
            return self.attr * 2

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    ret = ops.grad(net)(a)
    assert np.all(ret.asnumpy() == np.array([2, 2, 2]))
    assert np.all(net.attr.asnumpy() == np.array([1, 2, 3]))
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_getattr_grad_with_tensor_2():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.attr = 1

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x, y):
            self.attr = x
            m = self.attr * 2
            self.attr = y * 3
            n = self.attr + 1
            return m + n

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    b = Tensor([1, 1, 1])
    ret = ops.grad(net, (0, 1))(a, b)
    assert isinstance(ret, tuple)
    assert len(ret) == 2
    assert np.all(ret[0].asnumpy() == np.array([2, 2, 2]))
    assert np.all(ret[1].asnumpy() == np.array([3, 3, 3]))
    assert np.all(net.attr.asnumpy() == np.array([3, 3, 3]))
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_getattr_grad_with_tuple():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.attr = 1

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x, y):
            m = (x, y)
            self.attr = m
            a = self.attr[0] * 2
            b = self.attr[1] * 5
            return a + b

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    b = Tensor([1, 1, 1])
    ret = ops.grad(net, (0, 1))(a, b)
    assert isinstance(ret, tuple)
    assert len(ret) == 2
    assert np.all(ret[0].asnumpy() == np.array([2, 2, 2]))
    assert np.all(ret[1].asnumpy() == np.array([5, 5, 5]))
    assert np.all(net.attr[0].asnumpy() == np.array([1, 2, 3]))
    assert np.all(net.attr[1].asnumpy() == np.array([1, 1, 1]))
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@pytest.mark.skip(reason="Parameter name is not set")
@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_getattr_grad_with_tuple_2():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.attr = 1

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x, y):
            m = (x, x+1, y)
            self.attr = m
            a = self.attr[0] * 2
            b = self.attr[1] * 4
            c = self.attr[2] * 5
            return a + b + c

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    b = Tensor([1, 1, 1])
    ret = ops.grad(net, (0, 1))(a, b)
    assert isinstance(ret, tuple)
    assert len(ret) == 2
    assert np.all(ret[0].asnumpy() == np.array([6, 6, 6]))
    assert np.all(ret[1].asnumpy() == np.array([5, 5, 5]))
    assert np.all(net.attr[0].asnumpy() == np.array([1, 2, 3]))
    assert np.all(net.attr[1].asnumpy() == np.array([2, 3, 4]))
    assert np.all(net.attr[2].asnumpy() == np.array([1, 1, 1]))
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_getattr_grad_with_list():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.attr = 1

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x, y):
            m = [x, y]
            self.attr = m
            a = self.attr[0] * 2
            b = self.attr[1] * 5
            return a + b

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    b = Tensor([1, 1, 1])
    ret = ops.grad(net, (0, 1))(a, b)
    assert isinstance(ret, tuple)
    assert len(ret) == 2
    assert np.all(ret[0].asnumpy() == np.array([2, 2, 2]))
    assert np.all(ret[1].asnumpy() == np.array([5, 5, 5]))
    assert np.all(net.attr[0].asnumpy() == np.array([1, 2, 3]))
    assert np.all(net.attr[1].asnumpy() == np.array([1, 1, 1]))
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0


@pytest.mark.skip(reason="Parameter name is not set")
@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_setattr_getattr_grad_with_list_2():
    """
    Feature: One stage basic operation.
    Description: Test one stage basic operation.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.attr = 1

        @jit(mode="PIJit", jit_config={"compile_with_try": False})
        def construct(self, x, y):
            m = [x, x+1, y]
            self.attr = m
            a = self.attr[0] * 2
            b = self.attr[1] * 4
            c = self.attr[2] * 5
            return a + b + c

    context.set_context(mode=context.PYNATIVE_MODE)
    net = Net()
    a = Tensor([1, 2, 3])
    b = Tensor([1, 1, 1])
    ret = ops.grad(net, (0, 1))(a, b)
    assert isinstance(ret, tuple)
    assert len(ret) == 2
    assert np.all(ret[0].asnumpy() == np.array([6, 6, 6]))
    assert np.all(ret[1].asnumpy() == np.array([5, 5, 5]))
    assert np.all(net.attr[0].asnumpy() == np.array([1, 2, 3]))
    assert np.all(net.attr[1].asnumpy() == np.array([2, 3, 4]))
    assert np.all(net.attr[2].asnumpy() == np.array([1, 1, 1]))
    jcr = get_code_extra(Net.construct.__wrapped__)
    assert jcr is not None
    assert jcr["break_count_"] == 0
    assert jcr['stat'] == 'GRAPH_CALLABLE'
    assert jcr['break_count_'] == 0
