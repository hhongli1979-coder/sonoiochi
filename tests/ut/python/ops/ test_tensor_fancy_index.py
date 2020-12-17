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
# ============================================================================
""" test_tensor_slice """
import numpy as np

from mindspore import Tensor
from mindspore import context
from mindspore import dtype as mstype
from mindspore.nn import Cell
from mindspore.ops.composite import GradOperation


class NetWorkFancyIndex(Cell):
    def __init__(self, index):
        super(NetWorkFancyIndex, self).__init__()
        self.index = index

    def construct(self, tensor):
        return tensor[self.index]


def test_tensor_fancy_index_integer_list():
    context.set_context(mode=context.GRAPH_MODE, save_graphs=True)
    index = [0, 2, 1]
    net = NetWorkFancyIndex(index)
    input_np = np.arange(60).reshape(3, 4, 5)
    input_me = Tensor(input_np, dtype=mstype.float32)
    output_me = net(input_me).asnumpy()
    output_np = input_np[index]

    out_grad = Tensor(output_me)
    grad_net = GradOfFirstInput(net)
    grad_net.set_train()
    input_grad = grad_net(input_me, out_grad)
    input_grad_me = input_grad.asnumpy()
    out_grad_np = input_me.asnumpy()

    print(output_np, input_grad_me, out_grad_np)


def test_tensor_fancy_boolean_list():
    context.set_context(mode=context.GRAPH_MODE, save_graphs=True)
    index = [True, True, False]
    net = NetWorkFancyIndex(index)
    input_np = np.arange(60).reshape(3, 4, 5)
    input_me = Tensor(input_np, dtype=mstype.float32)
    output_me = net(input_me).asnumpy()
    output_np = input_np[index]

    out_grad = Tensor(output_me)
    grad_net = GradOfFirstInput(net)
    grad_net.set_train()
    input_grad = grad_net(input_me, out_grad)
    input_grad_me = input_grad.asnumpy()
    out_grad_np = input_me.asnumpy()

    print(output_np, input_grad_me, out_grad_np)


def test_tensor_fancy_integer_boolean_list():
    context.set_context(mode=context.GRAPH_MODE, save_graphs=True)
    index = [1, 2, True, False]
    net = NetWorkFancyIndex(index)
    input_np = np.arange(60).reshape(3, 4, 5)
    input_me = Tensor(input_np, dtype=mstype.float32)
    output_me = net(input_me).asnumpy()
    output_np = input_np[index]

    out_grad = Tensor(output_me)
    grad_net = GradOfFirstInput(net)
    grad_net.set_train()
    input_grad = grad_net(input_me, out_grad)
    input_grad_me = input_grad.asnumpy()
    out_grad_np = input_me.asnumpy()

    print(output_np, input_grad_me, out_grad_np)


class _Grad(Cell):
    """Grad"""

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
        if self.wrt_params:
            if self.real_inputs_count is None or self.sens_param is False:
                return self.grad(self.network, self.params)(*inputs)
            else:
                real_inputs = inputs[:self.real_inputs_count]
                sense_param_inputs = inputs[self.real_inputs_count:]
                return self.grad(self.network, self.params)(*real_inputs, sense_param_inputs)
        else:
            if self.real_inputs_count is None or self.sens_param is False:
                return self.grad(self.network)(*inputs)
            else:
                real_inputs = inputs[:self.real_inputs_count]
                sense_param_inputs = inputs[self.real_inputs_count:]
                return self.grad(self.network)(*real_inputs, sense_param_inputs)


class GradOfFirstInput(_Grad):
    """
    get grad of first input
    """

    def __init__(self, network, sens_param=True, real_inputs_count=None):
        super().__init__(grad=GradOperation(sens_param=sens_param),
                         network=network, real_inputs_count=real_inputs_count)
