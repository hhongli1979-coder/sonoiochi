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
from mindspore.ops.composite.base import add_flags
import pytest
import numpy as np

from mindspore import context
from mindspore import Tensor, nn
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from mindspore.common import dtype as mstype

grad_all = C.GradOperation(get_all=True)
grad_first = C.GradOperation()
context.set_context(device_target="Ascend")


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_single_for_01():
    class SingleForNet(nn.Cell):
        def __init__(self):
            super().__init__()
            self.add = P.Add()
            self.mul = P.Mul()

        def construct(self, x, y, z):
            x = self.add(x, y)
            for _ in range(0, 3):
                z = self.add(z, x)
            y = self.mul(z, y)
            return y

    class GradNet(nn.Cell):
        def __init__(self, net):
            super(GradNet, self).__init__()
            self.net = net

        def construct(self, *inputs):
            return grad_all(self.net)(*inputs)

    x = Tensor([2], mstype.int32)
    y = Tensor([5], mstype.int32)
    z = Tensor([4], mstype.int32)

    # graph mode
    context.set_context(mode=context.GRAPH_MODE)
    for_net = SingleForNet()
    for_net.add_flags(unroll_loop=True)
    net = GradNet(for_net)
    graph_forward_res = for_net(x, y, z)
    graph_backward_res = net(x, y, z)

    # pynative mode
    context.set_context(mode=context.PYNATIVE_MODE)
    for_net = SingleForNet()
    net = GradNet(for_net)
    pynative_forward_res = for_net(x, y, z)
    pynative_backward_res = net(x, y, z)

    # reset back
    context.set_context(mode=context.GRAPH_MODE)

    assert graph_forward_res == pynative_forward_res
    assert graph_backward_res == pynative_backward_res


class ForIfWithConstRange(nn.Cell):
    def __init__(self):
        super(ForIfWithConstRange, self).__init__()

    # scalar_gt in GPU is not supported yet.
    def construct(self, inputs):
        out = inputs
        for i in range(2):
            if i > 1:
                break
            out = out + inputs
        return out


class Grad(nn.Cell):
    def __init__(self, network):
        super(Grad, self).__init__()
        self.grad = C.GradOperation()
        self.network = network

    def construct(self, x):
        return self.grad(self.network)(x)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_grad_for_with_const_range():
    class ForWithConstRange(nn.Cell):
        def __init__(self):
            super(ForWithConstRange, self).__init__()

        def construct(self, inputs):
            out = inputs
            for _ in range(2):
                out = out + inputs
            return out

    inputs = Tensor(np.array(10).astype(np.float32))
    net = ForWithConstRange()
    net.add_flags(fold_loop=True)
    grad_net = Grad(net)
    result = grad_net(inputs)
    expect = np.array(3).astype(np.float32)
    assert np.all(result.asnumpy() == expect)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_grad_for_with_i_with_const_range():
    class ForWithIWithConstRange(nn.Cell):
        def __init__(self):
            super(ForWithIWithConstRange, self).__init__()

        # arithmetic operation for loop variable if the i is Number is not supported yet.
        def construct(self, inputs):
            out = inputs
            unused = 0
            for i in range(2):
                out = out + inputs
                unused = unused + i
            return out

    inputs = Tensor(np.array(10).astype(np.float32))
    net = ForWithIWithConstRange()
    grad_net = Grad(net)
    result = grad_net(inputs)
    expect = np.array(3).astype(np.float32)
    assert np.all(result.asnumpy() == expect)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_grad_for_with_variable_range():
    class ForWithVariableRange(nn.Cell):
        def __init__(self):
            super(ForWithVariableRange, self).__init__()
            self.loop_len = int(4)

        def construct(self, inputs):
            out = inputs
            for _ in range(self.loop_len):
                out = out + inputs
            return out

    inputs = Tensor(np.array(10).astype(np.float32))
    net = ForWithVariableRange()
    net.add_flags(fold_loop=True)
    grad_net = Grad(net)
    result = grad_net(inputs)
    expect = np.array(5).astype(np.float32)
    assert np.all(result.asnumpy() == expect)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_grad_for_with_tensor_variable_range():
    class ForWithTensorVariableRange(nn.Cell):
        def __init__(self):
            super(ForWithTensorVariableRange, self).__init__()
            x = Tensor(np.array(10).astype(np.float32))
            y = Tensor(np.array(10).astype(np.float32))
            z = Tensor(np.array(10).astype(np.float32))
            self.loop_tuple = (x, y, z)

        def construct(self, inputs):
            out = inputs
            for i in self.loop_tuple:
                out = out + i
            return out

    inputs = Tensor(np.array(10).astype(np.float32))
    net = ForWithTensorVariableRange()
    grad_net = Grad(net)
    result = grad_net(inputs)
    expect = np.array(1).astype(np.float32)
    assert np.all(result.asnumpy() == expect)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_grad_for_with_used_function():
    class ForWithUsedFunction(nn.Cell):
        def __init__(self):
            super(ForWithUsedFunction, self).__init__()

        def used_func(self, inputs, out):
            for _ in range(2):
                out = out + inputs
            return out

        def construct(self, inputs):
            out = inputs
            return self.used_func(inputs, out)

    inputs = Tensor(np.array(10).astype(np.float32))
    net = ForWithUsedFunction()
    net.add_flags(fold_loop=True)
    grad_net = Grad(net)
    result = grad_net(inputs)
    expect = np.array(3).astype(np.float32)
    assert np.all(result.asnumpy() == expect)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_grad_for_with_inner_function():
    class ForWithInnerFunction(nn.Cell):
        def __init__(self):
            super(ForWithInnerFunction, self).__init__()

        def construct(self, inputs):
            def inner(inp, out):
                for _ in range(2):
                    out = out + inputs
                return out

            out = inputs
            return inner(inputs, out)

    inputs = Tensor(np.array(10).astype(np.float32))
    net = ForWithInnerFunction()
    net.add_flags(fold_loop=True)
    grad_net = Grad(net)
    result = grad_net(inputs)
    expect = np.array(3).astype(np.float32)
    assert np.all(result.asnumpy() == expect)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_grad_for_with_i_used_function():
    class ForWithIWithUsedFunction(nn.Cell):
        def __init__(self):
            super(ForWithIWithUsedFunction, self).__init__()

        def used_func(self, inputs, out):
            for i in range(2):
                out = out + inputs
                i = i + 1
            return out

        def construct(self, inputs):
            out = inputs
            return self.used_func(inputs, out)

    inputs = Tensor(np.array(10).astype(np.float32))
    net = ForWithIWithUsedFunction()
    net.add_flags(fold_loop=True)
    with pytest.raises(RuntimeError):
        net(inputs)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_grad_for_with_i_inner_function():
    class ForWithIWithInnerFunction(nn.Cell):
        def __init__(self):
            super(ForWithIWithInnerFunction, self).__init__()

        def construct(self, inputs):
            def inner(inp, out):
                for i in range(2):
                    out = out + inp
                    i = i + 1
                return out

            out = inputs
            return inner(inputs, out)

    inputs = Tensor(np.array(10).astype(np.float32))
    net = ForWithIWithInnerFunction()
    net.add_flags(fold_loop=True)
    with pytest.raises(RuntimeError):
        net(inputs)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_grad_func_for_wo_i():
    @add_flags(fold_loop=True)
    def top(inputs):
        out = inputs
        for _ in range(2):
            out = out + inputs
        return out

    inputs = Tensor(np.array(10).astype(np.float32))
    result = grad_first(top)(inputs)
    expect = np.array(3).astype(np.float32)
    assert np.all(result.asnumpy() == expect)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_grad_func_for_with_i():
    @add_flags(fold_loop=True)
    def top(inputs):
        out = inputs
        for i in range(2):
            out = out + inputs
            i = i + 1
        return out

    inputs = Tensor(np.array(10).astype(np.float32))
    with pytest.raises(RuntimeError):
        grad_first(top)(inputs)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_grad_func_for_with_used_function():
    def used_func(inputs, out):
        for i in range(2):
            out = out + inputs
            i = i + 1
        return out

    @add_flags(fold_loop=True)
    def top(inputs):
        out = inputs
        return used_func(inputs, out)

    inputs = Tensor(np.array(10).astype(np.float32))
    result = grad_first(top)(inputs)
    expect = np.array(3).astype(np.float32)
    assert np.all(result.asnumpy() == expect)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_grad_func_for_with_inner_function():
    @add_flags(fold_loop=True)
    def top(inputs):
        def inner(inp, out):
            for _ in range(2):
                out = out + inp
            return out
        out = inputs
        return inner(inputs, out)

    inputs = Tensor(np.array(10).astype(np.float32))
    result = grad_first(top)(inputs)
    expect = np.array(3).astype(np.float32)
    assert np.all(result.asnumpy() == expect)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_grad_func_for_with_i_inner_function():
    @add_flags(fold_loop=True)
    def top(inputs):
        def inner(inp, out):
            for i in range(2):
                out = out + inp
                i = i + 1
            return out
        out = inputs
        return inner(inputs, out)

    inputs = Tensor(np.array(10).astype(np.float32))
    with pytest.raises(RuntimeError):
        grad_first(top)(inputs)
