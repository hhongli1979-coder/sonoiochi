# Copyright 2025 Huawei Technologies Co., Ltd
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

import os
import sys
import tempfile
from contextlib import contextmanager
import pytest
import numpy as np
import mindspore as ms
import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor, Parameter
from tests.mark_utils import arg_mark


class Capture():
    def __init__(self):
        self._old_stdout = sys.stdout
        self._stdout_fd = sys.stdout.fileno()
        self._saved_stdout_fd = os.dup(sys.stdout.fileno())
        self._file = tempfile.TemporaryFile(mode='w+t')
        self.output = ''

    def start(self):
        os.dup2(self._file.fileno(), self._stdout_fd)

    def stop(self):
        os.dup2(self._saved_stdout_fd, self._stdout_fd)
        os.close(self._saved_stdout_fd)
        sys.stdout = self._old_stdout
        self._file.seek(0)
        self.output = self._file.read()
        self._file.close()


@contextmanager
def capture(cap):
    cap.start()
    try:
        yield cap
    finally:
        cap.stop()


def check_output(output, patterns):
    assert output, "Capture output failed!"
    for pattern in patterns:
        assert output.find(pattern) != -1, "Unexpected output:\n" + output + "\n--- pattern ---\n" + pattern


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_forword_monad():
    """
    Feature: Test auto monad forward in graph.
    Description: Test auto monad forward in graph.
    Expectation: No Exception.
    """

    class UmonadForwaordNet(nn.Cell):
        def __init__(self):
            super(UmonadForwaordNet, self).__init__()
            self.weight0 = Parameter(Tensor(4, ms.float32), name="weight0")
            self.weight1 = Parameter(Tensor(2, ms.float32), name="weight1")

        def construct(self, x):
            print("before weight1:", self.weight1)
            self.weight1 = x * self.weight0
            print("after weight1:", self.weight1)
            return self.weight1

    cap = Capture()
    with capture(cap):
        context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
        net = UmonadForwaordNet()
        input_x = Tensor(2, ms.float32)
        forward_out = net(input_x)
        assert np.allclose(forward_out, 8)
    patterns = {
        'before weight1:\nTensor(shape=[], dtype=Float32, value=2)\nafter weight1:\n'
        'Tensor(shape=[], dtype=Float32, value=8)'}
    check_output(cap.output, patterns)


np_weight0 = np.array([1.0, 2.0, 3.0])
np_weight1 = np.array([4.0, 5.0, 6.0])
np_input_x = np.array([7.0, 8.0, 9.0])


def hook_with_print(grad):
    print("second print: ", grad)
    return grad * 2


class IOmonadNet(nn.Cell):
    def __init__(self):
        super(IOmonadNet, self).__init__()
        self.weight0 = Parameter(Tensor(np_weight0, ms.float32), name="weight0")
        self.weight1 = Parameter(Tensor(np_weight1, ms.float32), name="weight1")

    def construct(self, x):
        x = ops.InsertGradientOf(hook_with_print)(x)
        print("first print: ", x)
        return x


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('net', [IOmonadNet()])
def test_backword_iomonad(net):
    """
    Feature: Tensor.register_hook(hook_fn) inside graph.
    Description: Test register one hook on one tensor.
    Expectation: The grad of tensor is changed by hook.
    """
    cap = Capture()
    with capture(cap):
        context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
        input_x = Tensor(np_input_x, ms.float32)
        grad_op = ops.GradOperation(get_all=True, get_by_list=True)
        grad_net = grad_op(net, net.trainable_params())
        output = grad_net(input_x)
        graph_output_x_grad = output[0][0].asnumpy()
        graph_output_weight0_grad = output[1][0].asnumpy()
        graph_output_weight1_grad = output[1][1].asnumpy()

        assert np.allclose([2, 2, 2], graph_output_x_grad)
        assert np.allclose([0, 0, 0], graph_output_weight0_grad)
        assert np.allclose([0, 0, 0], graph_output_weight1_grad)
    patterns = {'first print: \nTensor(shape=[3], dtype=Float32, value=[ 7.00000000e+00  8.00000000e+00  '
                '9.00000000e+00])\nsecond print: \nTensor(shape=[3], dtype=Float32, value=[ 1.00000000e+00  '
                '1.00000000e+00  1.00000000e+00])\n'}
    check_output(cap.output, patterns)


def hook_with_assign(grad):
    grad.mul_(3)
    return grad


class UmonadNet(nn.Cell):
    def __init__(self):
        super(UmonadNet, self).__init__()
        self.weight0 = Parameter(Tensor(np_weight0, ms.float32), name="weight0")
        self.weight1 = Parameter(Tensor(np_weight1, ms.float32), name="weight1")

    def construct(self, x):
        x.register_hook(hook_with_assign)
        out = x + self.weight1 * self.weight0
        return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('net', [UmonadNet()])
def test_one_tensor_one_hook_umonad_1(net):
    """
    Feature: Tensor.register_hook(hook_fn) inside graph.
    Description: Test register one hook on one tensor.
    Expectation: The grad of tensor is changed by hook.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    input_x = Tensor(np_input_x, ms.float32)
    grad_op = ops.GradOperation(get_all=True, get_by_list=True)
    grad_net = grad_op(net, net.trainable_params())
    pynative_output = grad_net(input_x)
    print("pynative output: ", pynative_output)

    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    input_x = Tensor(np_input_x, ms.float32)
    grad_op = ops.GradOperation(get_all=True, get_by_list=True)
    grad_net = grad_op(net, net.trainable_params())
    graph_output = grad_net(input_x)
    print("graph output: ", graph_output)

    assert np.allclose(pynative_output[0][0].asnumpy(), graph_output[0][0].asnumpy())
    assert np.allclose(pynative_output[1][0].asnumpy(), graph_output[1][0].asnumpy())
    assert np.allclose(pynative_output[1][1].asnumpy(), graph_output[1][1].asnumpy())


def hook_with_assign_2(grad):
    grad.add_(2)
    return grad


class UmonadNet2(nn.Cell):
    def __init__(self):
        super(UmonadNet2, self).__init__()
        self.weight0 = Parameter(Tensor(np_weight0, ms.float32), name="weight0")
        self.weight1 = Parameter(Tensor(np_weight1, ms.float32), name="weight1")

    def construct(self, x):
        y = x * x
        x.register_hook(hook_with_assign_2)
        return y


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('net', [UmonadNet2()])
def test_one_tensor_one_hook_umonad_2(net):
    """
    Feature: Tensor.register_hook(hook_fn) inside graph.
    Description: Test register one hook on one tensor.
    Expectation: The grad of tensor is changed by hook.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    input_x = Tensor(np_input_x, ms.float32)
    grad_op = ops.GradOperation(get_all=True, get_by_list=True)
    grad_net = grad_op(net, net.trainable_params())
    output = grad_net(input_x)
    pynative_output_x_grad = output[0][0].asnumpy()
    pynative_output_weight0_grad = output[1][0].asnumpy()
    pynative_output_weight1_grad = output[1][1].asnumpy()

    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    input_x = Tensor(np_input_x, ms.float32)
    grad_op = ops.GradOperation(get_all=True, get_by_list=True)
    grad_net = grad_op(net, net.trainable_params())
    output = grad_net(input_x)
    graph_output_x_grad = output[0][0].asnumpy()
    graph_output_weight0_grad = output[1][0].asnumpy()
    graph_output_weight1_grad = output[1][1].asnumpy()

    assert np.allclose(pynative_output_x_grad, graph_output_x_grad)
    assert np.allclose(pynative_output_weight0_grad, graph_output_weight0_grad)
    assert np.allclose(pynative_output_weight1_grad, graph_output_weight1_grad)


def hook_with_assign_1(grad):
    print("hook_with_assign_1")
    grad.mul_(2)
    return grad


class UmonadTwiceNet(nn.Cell):
    def __init__(self):
        super(UmonadTwiceNet, self).__init__()
        self.weight0 = Parameter(Tensor(np_weight0, ms.float32), name="weight0")
        self.weight1 = Parameter(Tensor(np_weight1, ms.float32), name="weight1")

    def construct(self, x):
        # x.register_hook(hook_with_assign_1)
        x = ops.InsertGradientOf(hook_with_assign_1)(x)
        y = x + 1
        # y.register_hook(hook_with_assign_2)
        y = ops.InsertGradientOf(hook_with_assign_2)(y)
        out = x * self.weight1 * y
        return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('net', [UmonadTwiceNet()])
def test_one_tensor_one_hook_umonad_twice(net):
    """
    Feature: Tensor.register_hook(hook_fn) inside graph.
    Description: Test register one hook on one tensor.
    Expectation: The grad of tensor is changed by hook.
    """

    cap = Capture()
    with capture(cap):
        context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
        input_x = Tensor(np_input_x, ms.float32)
        grad_op = ops.GradOperation(get_all=True, get_by_list=True)
        grad_net = grad_op(net, net.trainable_params())
        graph_output = grad_net(input_x)
        assert np.allclose([124, 174, 232], graph_output[0][0].asnumpy())
        assert np.allclose([0, 0, 0], graph_output[1][0].asnumpy())
        assert np.allclose([56, 72, 90], graph_output[1][1].asnumpy())
    patterns = {'hook_with_assign_1\n'}
    check_output(cap.output, patterns)


class UmonadIOmonadNet(nn.Cell):
    def __init__(self):
        super(UmonadIOmonadNet, self).__init__()
        self.weight0 = Parameter(Tensor(np_weight0, ms.float32), name="weight0")
        self.weight1 = Parameter(Tensor(np_weight1, ms.float32), name="weight1")

    def construct(self, x):
        y = x + self.weight0
        y.add_(x)
        print("first print: ", y)
        x.register_hook(hook_with_print)
        print("third print: ", x)
        return y


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('net', [UmonadIOmonadNet()])
def test_one_tensor_one_hook_umonad_iomonad(net):
    """
    Feature: Tensor.register_hook(hook_fn) inside graph.
    Description: Test register one hook on one tensor.
    Expectation: The grad of tensor is changed by hook.
    """

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    input_x = Tensor(np_input_x, ms.float32)
    grad_op = ops.GradOperation(get_all=True, get_by_list=True)
    grad_net = grad_op(net, net.trainable_params())
    output = grad_net(input_x)
    graph_output_x_grad = output[0][0].asnumpy()
    graph_output_weight0_grad = output[1][0].asnumpy()
    graph_output_weight1_grad = output[1][1].asnumpy()

    print("graph_output_x_grad:", graph_output_x_grad)
    print("graph_output_weight0_grad:", graph_output_weight0_grad)
    print("graph_output_weight1_grad:", graph_output_weight1_grad)

    cap = Capture()
    with capture(cap):
        context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
        input_x = Tensor(np_input_x, ms.float32)
        grad_op = ops.GradOperation(get_all=True, get_by_list=True)
        grad_net = grad_op(net, net.trainable_params())
        output = grad_net(input_x)
        graph_output_x_grad = output[0][0].asnumpy()
        graph_output_weight0_grad = output[1][0].asnumpy()
        graph_output_weight1_grad = output[1][1].asnumpy()

        print("graph_output_x_grad:", graph_output_x_grad)
        print("graph_output_weight0_grad:", graph_output_weight0_grad)
        print("graph_output_weight1_grad:", graph_output_weight1_grad)

        assert np.allclose([4, 4, 4], graph_output_x_grad)
        assert np.allclose([1, 1, 1], graph_output_weight0_grad)
        assert np.allclose([0, 0, 0], graph_output_weight1_grad)
    patterns = {'first print: \nTensor(shape=[3], dtype=Float32, value=[ 1.50000000e+01  1.80000000e+01  '
                '2.10000000e+01])\nthird print: \nTensor(shape=[3], dtype=Float32, value=[ 7.00000000e+00  '
                '8.00000000e+00  9.00000000e+00])\nsecond print: \nTensor(shape=[3], dtype=Float32, '
                'value=[ 2.00000000e+00  2.00000000e+00  2.00000000e+00])'}
    check_output(cap.output, patterns)


def hook_double_with_print(grad):
    print("hook_double_with_print")
    return grad * 2


class HookInnerOuterNet(nn.Cell):
    def __init__(self):
        super(HookInnerOuterNet, self).__init__()
        self.weight0 = Parameter(Tensor(np_weight0, ms.float32), name="weight0")
        self.weight1 = Parameter(Tensor(np_weight1, ms.float32), name="weight1")

    def construct(self, x):
        x = x * self.weight0
        print("outer x:", x)
        x = ops.InsertGradientOf(hook_double_with_print)(x)
        # x.register_hook(hook_double_with_print) #成环
        out = x * self.weight1
        return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('net', [HookInnerOuterNet()])
def test_one_tensor_one_hook_iomonad_inner_outer(net):
    """
    Feature: Tensor.register_hook(hook_fn) inside graph.
    Description: Test register one hook on one tensor.
    Expectation: The grad of tensor is changed by hook.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    input_x = Tensor(np_input_x, ms.float32)
    grad_op = ops.GradOperation(get_all=True, get_by_list=True)
    grad_net = grad_op(net, net.trainable_params())
    output = grad_net(input_x)

    pynative_output_x_grad = output[0][0].asnumpy()
    pynative_output_weight0_grad = output[1][0].asnumpy()
    pynative_output_weight1_grad = output[1][1].asnumpy()

    print("pynative_output_x_grad:", pynative_output_x_grad)
    print("pynative_output_weight0_grad:", pynative_output_weight0_grad)
    print("pynative_output_weight1_grad:", pynative_output_weight1_grad)

    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    input_x = Tensor(np_input_x, ms.float32)
    grad_op = ops.GradOperation(get_all=True, get_by_list=True)
    grad_net = grad_op(net, net.trainable_params())
    output = grad_net(input_x)
    graph_output_x_grad = output[0][0].asnumpy()
    graph_output_weight0_grad = output[1][0].asnumpy()
    graph_output_weight1_grad = output[1][1].asnumpy()

    print("graph_output_x_grad:", graph_output_x_grad)
    print("graph_output_weight0_grad:", graph_output_weight0_grad)
    print("graph_output_weight1_grad:", graph_output_weight1_grad)

    assert np.allclose(pynative_output_x_grad, graph_output_x_grad)
    assert np.allclose(pynative_output_weight0_grad, graph_output_weight0_grad)
    assert np.allclose(pynative_output_weight1_grad, graph_output_weight1_grad)


def hook_double_with_print_test(grad):
    print("hook_double_with_print_test")
    return grad * 2


class HookIoMonadInCtrlFlowNet(nn.Cell):
    def __init__(self):
        super(HookIoMonadInCtrlFlowNet, self).__init__()
        self.weight0 = Parameter(Tensor(np_weight0, ms.float32), name="weight0")
        self.weight1 = Parameter(Tensor(np_weight1, ms.float32), name="weight1")

    def construct(self, x):
        if x[0] < 1000000:
            x.register_hook(hook_double_with_print_test)
        return x


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('net', [HookIoMonadInCtrlFlowNet()])
def test_one_tensor_one_hook_control_flow_iomonad(net):
    """
    Feature: Tensor.register_hook(hook_fn) inside graph.
    Description: Test register one hook on one tensor.
    Expectation: The grad of tensor is changed by hook.
    """

    cap = Capture()
    with capture(cap):
        context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
        input_x = Tensor(np_input_x, ms.float32)
        grad_op = ops.GradOperation(get_all=True, get_by_list=True)
        grad_net = grad_op(net, net.trainable_params())
        output = grad_net(input_x)
        output_x_grad = output[0][0].asnumpy()
        output_weight0_grad = output[1][0].asnumpy()
        output_weight1_grad = output[1][1].asnumpy()

        assert np.allclose(output_x_grad, [2, 2, 2])
        assert np.allclose(output_weight0_grad, [0, 0, 0])
        assert np.allclose(output_weight1_grad, [0, 0, 0])

    patterns = {'hook_double_with_print_test\n'}
    check_output(cap.output, patterns)


def hook_print(grad):
    print("grad:", grad)


class TwoHookInCtrlFlowNet(nn.Cell):
    def __init__(self):
        super(TwoHookInCtrlFlowNet, self).__init__()
        self.weight0 = Parameter(Tensor(np_weight0, ms.float32), name="weight0")
        self.weight1 = Parameter(Tensor(np_weight1, ms.float32), name="weight1")

    def construct(self, x):
        x = x * self.weight0
        x.register_hook(hook_print)
        x = x + 1
        if x[0] < 1000000:
            x.register_hook(hook_double_with_print_test)
        out = x * self.weight1
        return out


@pytest.mark.skip(reason='Not support yet')
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('net', [TwoHookInCtrlFlowNet()])
def test_one_tensor_two_hook(net):
    """
    Feature: Tensor.register_hook(hook_fn) inside graph.
    Description: Test register one hook on one tensor.
    Expectation: The grad of tensor is changed by hook.
    """

    cap = Capture()
    with capture(cap):
        context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
        input_x = Tensor(np_input_x, ms.float32)
        grad_op = ops.GradOperation(get_all=True, get_by_list=True)
        grad_net = grad_op(net, net.trainable_params())
        output = grad_net(input_x)
        output_x_grad = output[0][0].asnumpy()
        output_weight0_grad = output[1][0].asnumpy()
        output_weight1_grad = output[1][1].asnumpy()
        print("output_x_grad:", output_x_grad)
        print("output_weight0_grad:", output_weight0_grad)
        print("output_weight1_grad:", output_weight1_grad)

        assert np.allclose(output_x_grad, [8, 20, 36])
        assert np.allclose(output_weight0_grad, [56, 80, 108])
        assert np.allclose(output_weight1_grad, [8, 17, 28])

    patterns = {'hook_double_with_print_test\ngrad:'}
    check_output(cap.output, patterns)
