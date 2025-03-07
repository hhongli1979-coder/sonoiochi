# Copyright 2019 Huawei Technologies Co., Ltd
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

import numpy as np
import pytest

import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor, context, mint
from mindspore.common import dtype as mstype
from mindspore.common import Parameter
from mindspore.common.api import _cell_graph_executor
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from tests.ut.python.ops.test_math_ops import VirtualLoss
import re

def setup_function():
    context.set_auto_parallel_context(dataset_strategy="full_batch")


grad_all = C.GradOperation(get_all=True)


class NetWithLoss(nn.Cell):
    def __init__(self, network):
        super(NetWithLoss, self).__init__()
        self.loss = VirtualLoss()
        self.network = network

    def construct(self, x):
        predict = self.network(x)
        return self.loss(predict)


class GradWrap(nn.Cell):
    def __init__(self, network):
        super(GradWrap, self).__init__()
        self.network = network

    def construct(self, x):
        return grad_all(self.network)(x)


class NetWithLossTwoInput(nn.Cell):
    def __init__(self, network):
        super(NetWithLossTwoInput, self).__init__()
        self.loss = VirtualLoss()
        self.network = network

    def construct(self, x, y):
        predict = self.network(x, y)
        return self.loss(predict)


class GradWrapTwoInput(nn.Cell):
    def __init__(self, network):
        super(GradWrapTwoInput, self).__init__()
        self.network = network

    def construct(self, x, y):
        return grad_all(self.network)(x, y)


def compile_graph(net, device_num, x):
    context.set_auto_parallel_context(device_num=device_num, global_rank=0, parallel_mode="auto_parallel",
                                      search_mode="sharding_propagation")
    net.set_train()
    _cell_graph_executor.compile(net, x)


def compile_graph_two_input(net, device_num, x, y):
    context.set_auto_parallel_context(device_num=device_num, global_rank=0, parallel_mode="auto_parallel",
                                      search_mode="sharding_propagation")
    net.set_train()
    _cell_graph_executor.compile(net, x, y)



def test_mint():

    device_num = 8
    class MulNet(nn.Cell):
        def __init__(self):
            super().__init__()
            self.gamma = Parameter(Tensor(np.ones([128, 96]), dtype=ms.float32), name="gamma")
            mul_strategy = ((2, 1), (2, 1))
            def mul_func(x, y):
                x = mint.abs(x)
                return mint.mul(x, y)
            self.mul_shard = ms.shard(mul_func, in_strategy=((4, 1), (2, 1)))

        def construct(self, input_x, input_y):
            output = self.mul_shard(input_x, input_y)
            print("output:", output)
            return output
        

    class NetWithLoss1(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss1, self).__init__()
            self.mean = P.ReduceMean(keep_dims=False)
            self.network = network

        def construct(self, x, y):
            predict = self.network(x, y)
            return self.mean(predict, ())


 
    context.set_auto_parallel_context(device_num=device_num, global_rank=0, parallel_mode="auto_parallel",
                                      search_mode="sharding_propagation")
    
    net = GradWrapTwoInput(NetWithLoss1(MulNet()))
    net.set_train()

    x = Tensor(np.ones([128, 96]), dtype=ms.float32)
    y = Tensor(np.ones([128, 96]), dtype=ms.float32)


    _cell_graph_executor.compile(net, x, y, phase='train')
    strategies = _cell_graph_executor._get_shard_strategy(net)
    context._reset_auto_parallel_context()
    for (k, v) in strategies.items():
        print("cnode: {} strategy: {}".format(k, v))



def test_mint_matmul():

    device_num = 8
    class MatMulNet(nn.Cell):
        def __init__(self):
            super().__init__()
            self.gamma = Parameter(Tensor(np.ones([128, 96]), dtype=ms.float32), name="gamma")
            self.matmul = mint.matmul
            self.matmul_shard = ms.shard(self.matmul, in_strategy=((4, 2), (2, 1)))

        def construct(self, input_x, input_y):
            output = self.matmul_shard(input_x, input_y)
            print("output:", output)
            return output
        

    class NetWithLoss1(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss1, self).__init__()
            self.mean = P.ReduceMean(keep_dims=False)
            self.network = network

        def construct(self, x, y):
            predict = self.network(x, y)
            return self.mean(predict, ())


    context.set_auto_parallel_context(device_num=device_num, global_rank=0, parallel_mode="auto_parallel",
                                      search_mode="sharding_propagation")
    
    net = GradWrapTwoInput(NetWithLoss1(MatMulNet()))
    net.set_train()

    x = Tensor(np.ones([128, 96]), dtype=ms.float32)
    y = Tensor(np.ones([96, 96]), dtype=ms.float32)


    _cell_graph_executor.compile(net, x, y, phase='train')
    strategies = _cell_graph_executor._get_shard_strategy(net)
    context._reset_auto_parallel_context()
    for (k, v) in strategies.items():
        print("cnode: {} strategy: {}".format(k, v))


def test_mint_matmul_cell():

    device_num = 8
    class MatMulCell(nn.Cell):
        def __init__(self):
            super().__init__()
            self.gamma = Parameter(Tensor(np.ones([128, 96]), dtype=ms.float32), name="gamma")
            self.matmul = mint.matmul

        def construct(self, input_x, input_y):
            output = self.matmul(input_x, input_y)
            print("output:", output)
            return output
        
    
    class MatMulNet(nn.Cell):
        def __init__(self):
            super().__init__()
            self.gamma = Parameter(Tensor(np.ones([128, 96]), dtype=ms.float32), name="gamma")
            self.matmul_cell = MatMulCell()
            self.matmul_shard = ms.shard(self.matmul_cell, in_strategy=((4, 2), (2, 1)))

        def construct(self, input_x, input_y):
            output = self.matmul_shard(input_x, input_y)
            print("output:", output)
            return output
        

    class NetWithLoss1(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss1, self).__init__()
            self.mean = P.ReduceMean(keep_dims=False)
            self.network = network

        def construct(self, x, y):
            predict = self.network(x, y)
            return self.mean(predict, ())


    context.set_auto_parallel_context(device_num=device_num, global_rank=0, parallel_mode="auto_parallel",
                                      search_mode="sharding_propagation")
    
    net = GradWrapTwoInput(NetWithLoss1(MatMulNet()))
    net.set_train()

    x = Tensor(np.ones([128, 96]), dtype=ms.float32)
    y = Tensor(np.ones([96, 96]), dtype=ms.float32)


    _cell_graph_executor.compile(net, x, y, phase='train')
    strategies = _cell_graph_executor._get_shard_strategy(net)
    context._reset_auto_parallel_context()
    for (k, v) in strategies.items():
        print("cnode: {} strategy: {}".format(k, v))





def test_mint_matmul_with_p():

    device_num = 8
    class MatMulNet(nn.Cell):
        def __init__(self):
            super().__init__()
            self.gamma = Parameter(Tensor(np.ones([96, 96]), dtype=ms.float32), name="gamma")
            self.matmul = mint.matmul
            self.matmul_shard = ms.shard(self.matmul, in_strategy=((4, 2), (2, 1)))

        def construct(self, input_x, input_y):
            output = self.matmul_shard(input_x, self.gamma)
            print("output:", output)
            return output
        

    class NetWithLoss1(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss1, self).__init__()
            self.mean = P.ReduceMean(keep_dims=False)
            self.network = network

        def construct(self, x, y):
            predict = self.network(x, y)
            return self.mean(predict, ())


    context.set_auto_parallel_context(device_num=device_num, global_rank=0, parallel_mode="auto_parallel",
                                      search_mode="sharding_propagation")
    
    net = GradWrapTwoInput(NetWithLoss1(MatMulNet()))
    net.set_train()

    x = Tensor(np.ones([128, 96]), dtype=ms.float32)
    y = Tensor(np.ones([96, 96]), dtype=ms.float32)


    _cell_graph_executor.compile(net, x, y, phase='train')
    strategies = _cell_graph_executor._get_shard_strategy(net)
    context._reset_auto_parallel_context()
    for (k, v) in strategies.items():
        print("cnode: {} strategy: {}".format(k, v))


def test_relu_relu_mul_bd():
    device_num = 8

    class Net(nn.Cell):
        def __init__(self):
            super().__init__()
            self.gamma = Parameter(Tensor(np.ones([128, 96]), dtype=ms.float32), name="gamma")
            self.beta = Parameter(Tensor(np.ones([1, 96]), dtype=ms.float32), name="beta")
            self.add1 = P.TensorAdd()
            self.add2 = P.TensorAdd()
            self.relu1 = P.ReLU().shard(((4, 2), ))
            self.relu2 = P.ReLU().shard(((2, 1), ))
            self.relu3 = P.ReLU().shard(((1, 1), ))
            self.mul = P.Mul()

        def construct(self, x, y):
            out0 = self.add1(x, self.gamma)
            out1 = self.relu1(out0)
            out2 = self.relu2(y)
            out3 = self.mul(out1, out2)
            out4 = self.relu3(self.beta)
            out = self.add2(out3, out4)
            return out

    class NetWithLoss1(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss1, self).__init__()
            self.mean = P.ReduceMean(keep_dims=False)
            self.network = network

        def construct(self, x, y):
            predict = self.network(x, y)
            return self.mean(predict, ())
        
    context.set_auto_parallel_context(device_num=device_num, global_rank=0, parallel_mode="auto_parallel",
                                      search_mode="sharding_propagation")

    x = Tensor(np.ones([128, 96]), dtype=ms.float32)
    y = Tensor(np.ones([128, 1]), dtype=ms.float32)


    net = GradWrapTwoInput(NetWithLoss1(Net()))
    
    net.set_train()
    _cell_graph_executor.compile(net, x, y, phase='train')
    strategies = _cell_graph_executor._get_shard_strategy(net)
    context._reset_auto_parallel_context()
    for (k, v) in strategies.items():
        print("cnode: {} strategy: {}".format(k, v))



def test_bd_2_round():
    device_num = 8

    class Net(nn.Cell):
        def __init__(self):
            super().__init__()
            self.gamma = Parameter(Tensor(np.ones([128, 1]), dtype=ms.float32), name="gamma")
            self.beta = Parameter(Tensor(np.ones([1, 96]), dtype=ms.float32), name="beta")
            self.sub = P.Sub()
            self.add = P.TensorAdd()
            self.relu1 = P.ReLU()
            self.relu2 = P.ReLU().shard(((4, 2), ))
            self.relu3 = P.ReLU().shard(((1, 1), ))
            self.mul = P.Mul()

        def construct(self, x, y):
            # out0 = self.add(x, self.gamma)
            out1 = self.relu1(self.gamma)
            out2 = self.relu2(y)
            out3 = self.mul(out1, out2)
            out4 = self.relu3(self.beta)
            out = self.sub(out3, out4)
            return out

    class NetWithLoss1(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss1, self).__init__()
            self.mean = P.ReduceMean(keep_dims=False)
            self.network = network

        def construct(self, x, y):
            predict = self.network(x, y)
            return self.mean(predict, ())

    x = Tensor(np.ones([128, 1]), dtype=ms.float32)
    y = Tensor(np.ones([128, 96]), dtype=ms.float32)


    net = GradWrapTwoInput(NetWithLoss1(Net()))
    context.set_auto_parallel_context(device_num=device_num, global_rank=0, parallel_mode="auto_parallel",
                                      search_mode="sharding_propagation")
    net.set_train()
    _cell_graph_executor.compile(net, x, y, phase='train')
    strategies = _cell_graph_executor._get_shard_strategy(net)
    context._reset_auto_parallel_context()
    for (k, v) in strategies.items():
        print("cnode: {} strategy: {}".format(k, v))


def test_bd_2_round_2():
    device_num = 8
    class Net(nn.Cell):
        def __init__(self):
            super().__init__()
            self.gamma = Parameter(Tensor(np.ones([128, 1]), dtype=ms.float32), name="gamma")
            self.beta = Parameter(Tensor(np.ones([1, 96]), dtype=ms.float32), name="beta")
            self.alpha = Parameter(Tensor(np.ones([1, 96]), dtype=ms.float32), name="alpha")
            self.sub = P.Sub()
            self.add = P.TensorAdd()
            self.relu1 = P.ReLU()
            self.relu2 = P.ReLU().shard(((4, 2), ))
            self.relu3 = P.ReLU().shard(((1, 1), ))
            self.relu4 = P.ReLU()
            self.mul = P.Mul()
            self.div = P.Div()

        def construct(self, x, y):
            # out0 = self.add(x, self.gamma)
            out1 = self.relu1(self.gamma)
            out2 = self.relu2(y)
            out3 = self.mul(out1, out2)
            out4 = self.relu3(self.beta)
            out5 = self.sub(out3, out4)
            out6 = self.relu4(self.alpha)
            out = self.div(out5, out6)
            return out

    class NetWithLoss1(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss1, self).__init__()
            self.mean = P.ReduceMean(keep_dims=False)
            self.network = network

        def construct(self, x, y):
            predict = self.network(x, y)
            return self.mean(predict, ())

    x = Tensor(np.ones([128, 1]), dtype=ms.float32)
    y = Tensor(np.ones([128, 96]), dtype=ms.float32)


    net = GradWrapTwoInput(NetWithLoss1(Net()))
    context.set_auto_parallel_context(device_num=device_num, global_rank=0, parallel_mode="auto_parallel",
                                      search_mode="sharding_propagation")
    net.set_train()
    _cell_graph_executor.compile(net, x, y, phase='train')
    strategies = _cell_graph_executor._get_shard_strategy(net)
    context._reset_auto_parallel_context()
    for (k, v) in strategies.items():
        print("cnode: {} strategy: {}".format(k, v))
