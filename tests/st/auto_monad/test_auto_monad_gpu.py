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
import os
import subprocess
import pytest
import numpy as np
import mindspore as ms
import mindspore.ops.operations as P
import mindspore.nn as nn
from mindspore.nn import Cell
from mindspore import context, Tensor
from mindspore.common import ParameterTuple
from mindspore.common.parameter import Parameter
from mindspore.ops.composite import GradOperation

context.set_context(mode=context.GRAPH_MODE, device_target="GPU")


class _Grad(Cell):
    def __init__(self, grad, network, wrt_params=False, real_inputs_count=None):
        super().__init__()
        self.network = network
        self.grad = grad
        self.sens_param = self.grad.sens_param
        self.wrt_params = wrt_params
        self.real_inputs_count = real_inputs_count
        if self.wrt_params:
            self.params = ParameterTuple(self.network.trainable_params())

    def construct(self, *inputs):
        if self.real_inputs_count is None or self.sens_param is False:
            if self.wrt_params:
                return self.grad(self.network, self.params)(*inputs)
            return self.grad(self.network)(*inputs)

        real_inputs = inputs[:self.real_inputs_count]
        sense_param_inputs = inputs[self.real_inputs_count:]
        if self.wrt_params:
            return self.grad(self.network, self.params)(*real_inputs, sense_param_inputs)
        return self.grad(self.network)(*real_inputs, sense_param_inputs)


class GradOfAllInputs(_Grad):
    '''
    get grads of all inputs
    '''

    def __init__(self, network, sens_param=True, real_inputs_count=None):
        super().__init__(grad=GradOperation(get_all=True, sens_param=sens_param),
                         network=network, real_inputs_count=real_inputs_count)


class GradOfAllInputsAndParams(_Grad):
    '''
    get grads of all inputs and params
    '''

    def __init__(self, network, sens_param=True, real_inputs_count=None):
        super().__init__(grad=GradOperation(get_all=True, get_by_list=True, sens_param=sens_param),
                         network=network, wrt_params=True, real_inputs_count=real_inputs_count)


def _count_unequal_element(data_expected, data_me, rtol, atol):
    assert data_expected.shape == data_me.shape
    total_count = len(data_expected.flatten())
    error = np.abs(data_expected - data_me)
    greater = np.greater(error, atol + np.abs(data_me)*rtol)
    loss_count = np.count_nonzero(greater)
    assert (loss_count/total_count) < rtol, \
        "\ndata_expected_std:{0}\ndata_me_error:{1}\nloss:{2}".\
        format(data_expected[greater], data_me[greater], error[greater])


def allclose_nparray(data_expected, data_me, rtol, atol, equal_nan=True):
    if np.any(np.isnan(data_expected)):
        assert np.allclose(data_expected, data_me, rtol,
                           atol, equal_nan=equal_nan)
    elif not np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan):
        _count_unequal_element(data_expected, data_me, rtol, atol)
    else:
        assert True


class SideEffectCastAll(Cell):
    def __init__(self):
        super().__init__()
        self.cast = P.Cast()
        self.dtype = ms.float16
        np.random.seed(5)
        inputs1 = np.random.randn(5, 5)
        inputs2 = np.random.randn(5, 5)
        self.parameter_a = Parameter(Tensor(inputs1, ms.float32), name="a")
        self.parameter_b = Parameter(Tensor(inputs2, ms.float32), name="b")
        self.assign = P.Assign()

    def construct(self, x, y):
        self.assign(self.parameter_a, x)
        out_a = self.cast(self.parameter_a, self.dtype)
        self.assign(self.parameter_b, y)
        out_b = self.cast(self.parameter_b, self.dtype)
        return out_a, out_b


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_side_effect_castall():
    def clear_files():
        os.system("rm verbose_ir_files/*")

    def find_files(file, para):
        output = subprocess.check_output(
            ["grep '%s' verbose_ir_files/%s | wc -l" % (para, file)],
            shell=True)
        out = str(output, 'utf-8').strip()
        return out

    clear_files()
    context.set_context(mode=context.GRAPH_MODE, save_graphs=True)
    net = SideEffectCastAll()
    inputs1 = np.random.randn(5, 5)
    inputs2 = np.random.randn(5, 5)
    net(Tensor(inputs1, ms.float32), Tensor(inputs2, ms.float32))
    result = find_files('hwopt*cast_all*.ir', 'CastAll')
    assert result == '2'


class SideEffectControlFlowAssignDependWhileNet(Cell):
    def __init__(self):
        super().__init__()
        self.parameter1 = Parameter(
            Tensor([199.0], ms.float32), name="parameter1")
        self.assign = P.Assign()
        self.assignadd = P.AssignAdd()
        self.addn = P.AddN()
        self.depend = P.Depend()

    def construct(self, x, y, z):
        p1 = self.assign(self.parameter1, x)
        while self.parameter1 < y:
            x = self.addn((x, x))
            p2 = self.assignadd(self.parameter1, z)
            self.depend(p2, p1)
        return x

    def grad_mindspore_impl(self, params1, params2, params3, grad_ys):
        grad_net = GradOfAllInputsAndParams(self)
        grad_net.set_train()
        grad_out = grad_net(params1, params2, params3, grad_ys)
        return grad_out


# out1: 9. , out2: 1.114146e+28
@pytest.mark.skip(reason="not supported yet")
def test_side_effect_control_flow_assign_depend_while_net():
    net = SideEffectControlFlowAssignDependWhileNet()
    context.set_context(mode=context.GRAPH_MODE)
    out1 = net(Tensor([9.0], ms.float32), Tensor(
        [99.0], ms.float32), Tensor([1.0], ms.float32))
    net = SideEffectControlFlowAssignDependWhileNet()
    context.set_context(mode=context.PYNATIVE_MODE)
    out2 = net(Tensor([9.0], ms.float32), Tensor(
        [99.0], ms.float32), Tensor([1.0], ms.float32))
    allclose_nparray(out1.asnumpy(), out2.asnumpy(), 0.001, 0.001)


class Addn(Cell):
    def __init__(self):
        super().__init__()
        self.parameter3 = Parameter(Tensor([1.0], ms.float32),
                                    name="parameter3")
        self.parameter4 = Parameter(Tensor([3.0], ms.float32),
                                    name="parameter4")
        self.addn = P.AddN()

    def construct(self, inputs):
        out = self.addn((inputs, self.parameter3, self.parameter4))
        return out


class Relu(Cell):
    def __init__(self):
        super().__init__()
        self.relu = P.ReLU()

    def construct(self, inputs):
        out = self.relu(inputs)
        return out


class SideEffectTwoAssignTwoAddnDependencyNet(Cell):
    def __init__(self):
        super().__init__()
        self.parameter1 = Parameter(Tensor([1.0], ms.float32),
                                    name="parameter1")
        self.parameter2 = Parameter(Tensor([3.0], ms.float32),
                                    name="parameter2")
        self.assign = P.Assign()
        self.addN = P.AddN()

    def construct(self, inputs):
        self.assign(self.parameter1, inputs)
        out = self.addN((inputs, self.parameter1, self.parameter2))
        self.assign(self.parameter2, inputs)
        out = self.addN((out, self.parameter1, self.parameter2))
        return out

    def grad_mindspore_impl(self, params, grad_ys):
        grad_net = GradOfAllInputsAndParams(self)
        grad_net.set_train()
        grad_out = grad_net(params, grad_ys)
        return grad_out


class SideEffectSequentialAssignAddnReluNet(Cell):
    def __init__(self):
        super().__init__()
        self.parameter5 = Parameter(Tensor([13.0], ms.float32),
                                    name="parameter5")
        self.memorycell = SideEffectTwoAssignTwoAddnDependencyNet()
        self.addN = Addn()
        self.relu = Relu()
        self.addn = P.AddN()
        self.sequential = nn.SequentialCell(
            [self.relu, self.addN, self.memorycell])

    def construct(self, x, y):
        x = self.sequential(x)
        y = self.sequential(y)
        out = self.addn((x, y, self.parameter5))
        return out

    def grad_mindspore_impl(self, params1, params2, grad_ys):
        grad_net = GradOfAllInputsAndParams(self)
        grad_net.set_train()
        grad_out = grad_net(params1, params2, grad_ys)
        return grad_out


# Segmentation fault in mindspore/core/ir/func_graph.h (379)
# PYNATIVE_MODE: mindspore::FuncGraph::ClearIsolateNodes
@pytest.mark.skip(reason="not supported yet")
def test_side_effect_grad_sequential_assign_addn_relu():
    net = SideEffectSequentialAssignAddnReluNet()
    context.set_context(mode=context.GRAPH_MODE)
    grad_ys = Tensor([18.0], ms.float32)
    inputs1 = Tensor([9.0], ms.float32)
    inputs2 = Tensor([19.0], ms.float32)
    out1 = net.grad_mindspore_impl(inputs1, inputs2, grad_ys)
    net = SideEffectSequentialAssignAddnReluNet()
    context.set_context(mode=context.PYNATIVE_MODE)
    out2 = net.grad_mindspore_impl(inputs1, inputs2, grad_ys)
    assert (len(out2[0]) == 2)
    assert (len(out2[1]) == 5)
    allclose_nparray(out1[0][0].asnumpy(), out2[0][0].asnumpy(), 0.001, 0.001)
    allclose_nparray(out1[0][1].asnumpy(), out2[0][1].asnumpy(), 0.001, 0.001)
    allclose_nparray(out1[1][0].asnumpy(), out2[1][0].asnumpy(), 0.001, 0.001)
    allclose_nparray(out1[1][1].asnumpy(), out2[1][1].asnumpy(), 0.001, 0.001)
    allclose_nparray(out1[1][2].asnumpy(), out2[1][2].asnumpy(), 0.001, 0.001)
    allclose_nparray(out1[1][3].asnumpy(), out2[1][3].asnumpy(), 0.001, 0.001)
    allclose_nparray(out1[1][4].asnumpy(), out2[1][4].asnumpy(), 0.001, 0.001)


class SideEffectSequentialAppendAssignAddnReluNet(Cell):
    def __init__(self):
        super().__init__()
        self.parameter5 = Parameter(Tensor([13.0], ms.float32),
                                    name="parameter5")
        self.memorycell = SideEffectTwoAssignTwoAddnDependencyNet()
        self.assign = P.Assign()
        self.addN = Addn()
        self.relu = Relu()
        self.addn = P.AddN()
        self.sequential = nn.SequentialCell([self.relu, self.addN])
        self.sequential.append(self.memorycell)

    def construct(self, x, y):
        x = self.sequential(x)
        y = self.sequential(y)
        out = self.addn((x, y, self.parameter5))
        return out

    def grad_mindspore_impl(self, params1, params2, grad_ys):
        grad_net = GradOfAllInputsAndParams(self)
        grad_net.set_train()
        grad_out = grad_net(params1, params2, grad_ys)
        return grad_out


# Segmentation fault in mindspore/core/ir/func_graph.h (379)
# PYNATIVE_MODE: mindspore::FuncGraph::ClearIsolateNodes
@pytest.mark.skip(reason="not supported yet")
def test_side_effect_grad_sequential_append_assign_addn_relu():
    net = SideEffectSequentialAppendAssignAddnReluNet()
    context.set_context(mode=context.GRAPH_MODE)
    grad_ys = Tensor([18.0], ms.float32)
    inputs1 = Tensor([9.0], ms.float32)
    inputs2 = Tensor([19.0], ms.float32)
    out1 = net.grad_mindspore_impl(inputs1, inputs2, grad_ys)
    net = SideEffectSequentialAppendAssignAddnReluNet()
    context.set_context(mode=context.PYNATIVE_MODE)
    out2 = net.grad_mindspore_impl(inputs1, inputs2, grad_ys)
    assert (len(out2[0]) == 2)
    assert (len(out2[1]) == 5)
    allclose_nparray(out1[0][0].asnumpy(), out2[0][0].asnumpy(), 0.001, 0.001)
    allclose_nparray(out1[0][1].asnumpy(), out2[0][1].asnumpy(), 0.001, 0.001)
    allclose_nparray(out1[1][0].asnumpy(), out2[1][0].asnumpy(), 0.001, 0.001)
    allclose_nparray(out1[1][1].asnumpy(), out2[1][1].asnumpy(), 0.001, 0.001)
    allclose_nparray(out1[1][2].asnumpy(), out2[1][2].asnumpy(), 0.001, 0.001)
    allclose_nparray(out1[1][3].asnumpy(), out2[1][3].asnumpy(), 0.001, 0.001)
    allclose_nparray(out1[1][4].asnumpy(), out2[1][4].asnumpy(), 0.001, 0.001)
