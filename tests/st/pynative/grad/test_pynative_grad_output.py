# Copyright 2022 Huawei Technologies Co., Ltd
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
import pytest

from mindspore import nn
from mindspore import ops
from mindspore import context, Tensor
from mindspore import Parameter, ParameterTuple


class MultiInpAndParams(nn.Cell):
    def __init__(self):
        super(MultiInpAndParams, self).__init__()
        self.a = Tensor(np.array([1]).astype(np.float32))
        self.param1 = Parameter(Tensor(np.array([2]).astype(np.float32)), name='param1', requires_grad=True)
        self.param2 = Parameter(Tensor(np.array([3]).astype(np.float32)), name='param2', requires_grad=True)
        self.addn = ops.AddN()

    def construct(self, x, y):
        out = self.addn((x, y))
        out = out * self.param1
        out = out * self.param2
        out = out + self.a
        return out


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_multi_input_and_param_grad():
    """
    Feature: multi-input and multi-param
    Description: Grad for input data and parameter at the same time.
    Expectation: The gradients of input data and parameters in form of `tuple`.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    x = Tensor(np.array([5]).astype(np.float32))
    y = Tensor(np.array([6]).astype(np.float32))
    net = MultiInpAndParams()
    out = net(x, y)
    assert np.allclose(out.asnumpy(), 67, 0.000001, 0.000001)
    grad_op = ops.GradOperation(get_all=True, get_by_list=True, sens_param=False)
    grad = grad_op(net, ParameterTuple(net.trainable_params()))(x, y)
    assert isinstance(grad, tuple) is True and len(grad) == 2
    assert isinstance(grad[0], tuple) is True and len(grad[0]) == 2
    assert isinstance(grad[1], tuple) is True and len(grad[1]) == 2
    assert np.allclose(grad[0][0].asnumpy(), 6, 0.000001, 0.000001)
    assert np.allclose(grad[0][1].asnumpy(), 6, 0.000001, 0.000001)
    assert np.allclose(grad[1][0].asnumpy(), 33, 0.000001, 0.000001)
    assert np.allclose(grad[1][1].asnumpy(), 22, 0.000001, 0.000001)


class SingleInpAndParams(nn.Cell):
    def __init__(self):
        super(SingleInpAndParams, self).__init__()
        self.a = Tensor(np.array([1]).astype(np.float32))
        self.param1 = Parameter(Tensor(np.array([2]).astype(np.float32)), name='param1', requires_grad=True)

    def construct(self, x):
        out = x * self.param1
        out = out + self.a
        return out


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_single_input_and_param_grad():
    """
    Feature: single-input and single-param
    Description: Grad for input data and parameter at the same time.
    Expectation: The gradients of input data and parameters in form of `Tensor`.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    x = Tensor(np.array([5]).astype(np.float32))
    net = SingleInpAndParams()
    out = net(x)
    assert np.allclose(out.asnumpy(), 11, 0.000001, 0.000001)
    grad_op = ops.GradOperation(get_all=True, get_by_list=True, sens_param=False)
    grad = grad_op(net, net.trainable_params())(x)
    assert isinstance(grad, tuple) is True and len(grad) == 2
    assert isinstance(grad[0], Tensor) is True
    assert isinstance(grad[1], Tensor) is True
    assert np.allclose(grad[0].asnumpy(), 2, 0.000001, 0.000001)
    assert np.allclose(grad[1].asnumpy(), 5, 0.000001, 0.000001)


class SingleInpAndMultiParams(nn.Cell):
    def __init__(self):
        super(SingleInpAndMultiParams, self).__init__()
        self.a = Tensor(np.array([1]).astype(np.float32))
        self.param1 = Parameter(Tensor(np.array([2]).astype(np.float32)), name='param1', requires_grad=True)
        self.param2 = Parameter(Tensor(np.array([3]).astype(np.float32)), name='param2', requires_grad=True)

    def construct(self, x):
        out = x * self.param1
        out = out * self.param2
        out = out + self.a
        return out


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_single_input_and_multi_param_grad():
    """
    Feature: single-input and multi-param
    Description: Grad for input data and parameter at the same time.
    Expectation: The gradients of input data in form of `Tensor` and parameters in form of `tuple`.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    x = Tensor(np.array([5]).astype(np.float32))
    net = SingleInpAndMultiParams()
    out = net(x)
    assert np.allclose(out.asnumpy(), 31, 0.000001, 0.000001)
    grad_op = ops.GradOperation(get_all=True, get_by_list=True, sens_param=False)
    grad = grad_op(net, ParameterTuple(net.trainable_params()))(x)
    assert isinstance(grad, tuple) is True and len(grad) == 2
    assert isinstance(grad[0], Tensor) is True
    assert isinstance(grad[1], tuple) is True and len(grad) == 2
    assert np.allclose(grad[0].asnumpy(), 6, 0.000001, 0.000001)
    assert np.allclose(grad[1][0].asnumpy(), 15, 0.000001, 0.000001)
    assert np.allclose(grad[1][1].asnumpy(), 10, 0.000001, 0.000001)


class MultiInpAndSingleParams(nn.Cell):
    def __init__(self):
        super(MultiInpAndSingleParams, self).__init__()
        self.a = Tensor(np.array([1]).astype(np.float32))
        self.param1 = Parameter(Tensor(np.array([2]).astype(np.float32)), name='param1', requires_grad=True)
        self.addn = ops.AddN()

    def construct(self, x, y):
        out = self.addn((x, y))
        out = out * self.param1
        out = out + self.a
        return out


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_multi_input_and_single_param_grad():
    """
    Feature: multi-input and single-param
    Description: Grad for input data and parameter at the same time.
    Expectation: The gradients of input data in form of `tuple` and parameters in form of `Tensor`.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    x = Tensor(np.array([5]).astype(np.float32))
    y = Tensor(np.array([6]).astype(np.float32))
    net = MultiInpAndSingleParams()
    out = net(x, y)
    assert np.allclose(out.asnumpy(), 23, 0.000001, 0.000001)
    grad_op = ops.GradOperation(get_all=True, get_by_list=True, sens_param=False)
    grad = grad_op(net, net.trainable_params())(x, y)
    assert isinstance(grad, tuple) is True and len(grad) == 2
    assert isinstance(grad[0], tuple) is True and len(grad) == 2
    assert isinstance(grad[1], Tensor) is True
    assert np.allclose(grad[0][0].asnumpy(), 2, 0.000001, 0.000001)
    assert np.allclose(grad[0][1].asnumpy(), 2, 0.000001, 0.000001)
    assert np.allclose(grad[1][0].asnumpy(), 11, 0.000001, 0.000001)


class NoneInpAndParams(nn.Cell):
    def __init__(self):
        super(NoneInpAndParams, self).__init__()
        self.a = Tensor(np.array([1]).astype(np.float32))

    def construct(self):
        out = self.a + self.a
        return out


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_none_input_and_param_grad():
    """
    Feature: none-input and none-param
    Description: Grad for input data and parameter at the same time.
    Expectation: The gradients of input data in form of `none` and parameters in form of `none`.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    net = NoneInpAndParams()
    out = net()
    assert np.allclose(out.asnumpy(), 2, 0.000001, 0.000001)
    grad_op = ops.GradOperation(get_all=True, get_by_list=True, sens_param=False)
    grad = grad_op(net, ParameterTuple(net.trainable_params()))()
    assert isinstance(grad, tuple) is True and len(grad) == 2
    assert (grad[0] is None) is True
    assert (grad[1] is None) is True


class NoneInp(nn.Cell):
    def __init__(self):
        super(NoneInp, self).__init__()
        self.a = Tensor(np.array([1]).astype(np.float32))

    def construct(self):
        out = self.a + self.a
        return out


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_none_input_grad():
    """
    Feature: none-input
    Description: Grad for input data.
    Expectation: The gradients of input data in form of `none`.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    net = NoneInp()
    out = net()
    assert np.allclose(out.asnumpy(), 2, 0.000001, 0.000001)
    grad_op = ops.GradOperation(get_all=True, sens_param=False)
    grad = grad_op(net)()
    assert (grad is None) is True


class NoneInp2(nn.Cell):
    def __init__(self):
        super(NoneInp2, self).__init__()
        self.a = Tensor(np.array([1]).astype(np.float32))

    def construct(self, x, y):
        out = self.a + self.a
        return out


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_none_input_grad2():
    """
    Feature: input data does not participate in forward calculation.
    Description: Grad for input data.
    Expectation: The gradients of input data in form of `tuple(none)`.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    x = Tensor(np.array([5]).astype(np.float32))
    y = Tensor(np.array([6]).astype(np.float32))
    net = NoneInp2()
    out = net(x, y)
    assert np.allclose(out.asnumpy(), 2, 0.000001, 0.000001)
    grad_op = ops.GradOperation(get_all=True, sens_param=False)
    grad = grad_op(net)(x, y)
    assert isinstance(grad, tuple) is True and len(grad) == 2
    assert (grad[0] is None) is True
    assert (grad[1] is None) is True


class NoneWeight(nn.Cell):
    def __init__(self):
        super(NoneWeight, self).__init__()
        self.a = Tensor(np.array([1]).astype(np.float32))

    def construct(self, x):
        out = x * x
        out = out + self.a
        return out


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_none_weight_grad():
    """
    Feature: none-weight
    Description: Grad for parameter.
    Expectation: The gradients of parameter in form of `none`.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    x = Tensor(np.array([5]).astype(np.float32))
    net = NoneWeight()
    out = net(x)
    assert np.allclose(out.asnumpy(), 26, 0.000001, 0.000001)
    grad_op = ops.GradOperation(get_by_list=True, sens_param=False)
    grad = grad_op(net, ParameterTuple(net.trainable_params()))(x)
    assert (grad is None) is True


class NoneWeight2(nn.Cell):
    def __init__(self):
        super(NoneWeight2, self).__init__()
        self.a = Tensor(np.array([1]).astype(np.float32))
        self.param1 = Parameter(Tensor(np.array([2]).astype(np.float32)), name='param1', requires_grad=True)
        self.param2 = Parameter(Tensor(np.array([3]).astype(np.float32)), name='param2', requires_grad=True)

    def construct(self, x, y):
        out = x + y
        out = out + self.a
        return out


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_none_weight_grad2():
    """
    Feature: parameter does not participate in forward calculation.
    Description: Grad for parameter.
    Expectation: The gradients of parameter in form of `tuple(none)`.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    x = Tensor(np.array([5]).astype(np.float32))
    y = Tensor(np.array([6]).astype(np.float32))
    net = NoneWeight2()
    out = net(x, y)
    assert np.allclose(out.asnumpy(), 12, 0.000001, 0.000001)
    grad_op = ops.GradOperation(get_by_list=True, sens_param=False)
    grad = grad_op(net, ParameterTuple(net.trainable_params()))(x, y)
    assert isinstance(grad, tuple) is True and len(grad) == 2
    assert (grad[0] is None) is True
    assert (grad[1] is None) is True


class FirstInpGrad(nn.Cell):
    def __init__(self):
        super(FirstInpGrad, self).__init__()
        self.a = Tensor(np.array([1]).astype(np.float32))
        self.param1 = Parameter(Tensor(np.array([2]).astype(np.float32)), name='param1', requires_grad=True)
        self.param2 = Parameter(Tensor(np.array([3]).astype(np.float32)), name='param2', requires_grad=True)

    def construct(self):
        out = self.a * self.param1
        out = out * self.param2
        return out


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_first_inp_grad():
    """
    Feature: Gradient for first input data (no input data).
    Description: Grad for first input data (no input data).
    Expectation: The gradient of first input data in form of `none`.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    net = FirstInpGrad()
    out = net()
    assert np.allclose(out.asnumpy(), 6, 0.000001, 0.000001)
    grad_op = ops.GradOperation()
    grad = grad_op(net)()
    assert (grad is None) is True


class FirstInpGrad2(nn.Cell):
    def __init__(self):
        super(FirstInpGrad2, self).__init__()
        self.a = Tensor(np.array([1]).astype(np.float32))
        self.param1 = Parameter(Tensor(np.array([2]).astype(np.float32)), name='param1', requires_grad=True)
        self.param2 = Parameter(Tensor(np.array([3]).astype(np.float32)), name='param2', requires_grad=True)

    def construct(self, x, y):
        out = self.a * self.param1
        out = out * self.param2
        return out


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_first_inp_grad2():
    """
    Feature: Gradient for first input data, which does not participate in forward calculation.
    Description: Grad for first input data, does not participate in forward calculation.
    Expectation: The gradient of first input data in form of `tuple(none)`.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    x = Tensor(np.array([5]).astype(np.float32))
    y = Tensor(np.array([6]).astype(np.float32))
    net = FirstInpGrad2()
    out = net(x, y)
    assert np.allclose(out.asnumpy(), 6, 0.000001, 0.000001)
    grad_op = ops.GradOperation()
    grad = grad_op(net)(x, y)
    assert (grad is None) is True


class FirstInpGrad3(nn.Cell):
    def __init__(self):
        super(FirstInpGrad3, self).__init__()
        self.a = Tensor(np.array([1]).astype(np.float32))
        self.param1 = Parameter(Tensor(np.array([2]).astype(np.float32)), name='param1', requires_grad=True)
        self.param2 = Parameter(Tensor(np.array([3]).astype(np.float32)), name='param2', requires_grad=True)

    def construct(self, x, y):
        out = x + y
        out = out * self.param1
        out = out * self.param2
        out = out * self.a
        return out


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_first_inp_grad3():
    """
    Feature: Gradient for first input data.
    Description: Grad for first input data.
    Expectation: The gradient of first input data in form of `Tensor`.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    x = Tensor(np.array([5]).astype(np.float32))
    y = Tensor(np.array([6]).astype(np.float32))
    net = FirstInpGrad3()
    out = net(x, y)
    assert np.allclose(out.asnumpy(), 66, 0.000001, 0.000001)
    grad_op = ops.GradOperation()
    grad = grad_op(net)(x, y)
    assert isinstance(grad, Tensor) is True
    assert np.allclose(grad.asnumpy(), 6, 0.000001, 0.000001)
