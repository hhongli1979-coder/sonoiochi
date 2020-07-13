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
""" test control ops """
import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor
from mindspore import context
from mindspore import nn
from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore.ops import composite as C
from mindspore.ops import functional as F
from mindspore.ops import operations as P
from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore.common import ms_function
from tests.vm_impl.math_ops_vm_impl import *
context.set_context(save_graphs=True)


def test_cell_with_fv_as_arg(x_init, y_init):
    class Net(nn.Cell):
        def __init__(self):
            """"""
            super(Net, self).__init__()
            self.square = P.Square()
            self.add = P.TensorAdd()
            self.value = Tensor(3, dtype=ms.float32)
            self.switch = P.GeSwitch()
            self.merge = P.Merge()
            self.less = P.Less()

        def construct(self, x, y):
            cond = self.less(x, y)
            st1, sf1 = self.switch(x, cond)
            st2, sf2 = self.switch(y, cond)
            add_ret = self.add(st1, st2)
            st3, sf3 = self.switch(self.value, cond)
            sq_ret = self.square(sf3)
            ret = self.merge((add_ret, sq_ret))
            return ret[0]

    x = Tensor(x_init, dtype=ms.float32)
    y = Tensor(y_init, dtype=ms.float32)
    net = Net()
    output = net(x, y)
    return output

def test_attribute_continous():
    class Net(nn.Cell):
        def __init__(self, auto_prefix=True, flags=None):
            super(Net, self).__init__()

        def construct(self, x, y):
            return ms.ops.operations.TensorAdd()(x, y)
    net = Net()
    x = Tensor(np.ones([2,3]), dtype=ms.float32)
    y = Tensor(np.ones([2,3]), dtype=ms.float32)
    out = net(x, y)

def test_for_in():
    class Net(nn.Cell):
        def __init__(self, auto_prefix=True, flags=None):
            super(Net, self).__init__()
            self.v = (1, 2, 3, 4)
        def construct(self, x, y):
            t = x
            for _ in self.v:
                t = t + x + y
            return t
    net = Net()
    x = Tensor(np.ones([2,3]), dtype=ms.float32)
    y = Tensor(np.ones([2,3]), dtype=ms.float32)
    out = net(x, y)

def test_cell_construct():
    class Net(nn.Cell):
        def __init__(self, auto_prefix=True, flags=None):
            super(Net, self).__init__()

        def construct(self, x, y):
            return ms.ops.operations.TensorAdd()(x, y)
    class ConstcutNet(nn.Cell):
        def __init__(self, auto_prefix=True, flags=None):
            super(ConstcutNet, self).__init__()
        def construct(self, x, y):
            return Net()(x, y)
    net = ConstcutNet()
    x = Tensor(np.ones([2,3]), dtype=ms.float32)
    y = Tensor(np.ones([2,3]), dtype=ms.float32)
    out = net(x, y)

def test_constant_fold():
    class Net(nn.Cell):
        def __init__(self, auto_prefix=True, flags=None):
            super(Net, self).__init__()
            self.v = (1, 2, 3, 4)
            self.t1 = Tensor(np.ones([2,3]), dtype=ms.float32)
            self.t2 = Tensor(np.ones([2,3]), dtype=ms.float32)
            
        def construct(self, x, y):
            return x + y + self.t1 + self.t2
    net = Net()
    x = Tensor(np.ones([2,3]), dtype=ms.float32)
    y = Tensor(np.ones([2,3]), dtype=ms.float32)
    out = net(x, y)

def mul(x, y):
    return x * y

def test_map_tensor():
    class Net(nn.Cell):
        def __init__(self, auto_prefix=True, flags=None):
            super(Net, self).__init__()
            self.v = (1, 2, 3, 4)
            self.t1 = Tensor(np.ones([2,3]), dtype=ms.float32)
            self.t2 = Tensor(np.ones([2,3]), dtype=ms.float32)
            
        def construct(self, x, y):
            return map(mul, x, y)
    net = Net()
    x = Tensor(np.ones([2,3]), dtype=ms.float32)
    y = Tensor(np.ones([2,3]), dtype=ms.float32)
    out = net(x, y)


@ms_function
def mul_ms(x, y):
    return x * y

def test_ms_function_inside():
    class Net(nn.Cell):
        def __init__(self, auto_prefix=True, flags=None):
            super(Net, self).__init__()
            self.v = (1, 2, 3, 4)
            self.t1 = Tensor(np.ones([2,3]), dtype=ms.float32)
            self.t2 = Tensor(np.ones([2,3]), dtype=ms.float32)
            
        def construct(self, x, y):
            return mul_ms(x, y)
    net = Net()
    x = Tensor(np.ones([2,3]), dtype=ms.float32)
    y = Tensor(np.ones([2,3]), dtype=ms.float32)
    out = net(x, y)

def test_assign_one_number():
    class TensorSetItemNumber(nn.Cell):
        def __init__(self):
            super(TensorSetItemNumber, self).__init__()
            self.const = Tensor(np.ones((6, 7, 8)), ms.float32)
            self.param = Parameter(Tensor(np.arange(6 * 7 * 8).reshape((6, 7, 8)), ms.float32), name="weight")
            self.value = 99.0

        def construct(self, index_0, index_1):
            self.param[1] = self.value
            ret = self.param + self.const
            return ret
    net = TensorSetItemNumber()
    x = Tensor(np.ones([2,3]), dtype=ms.float32)
    y = Tensor(np.ones([2,3]), dtype=ms.float32)
    out = net(x, y)


def test_another_object():
    class MyNet(nn.Cell):
        def __init__(self):
            super(MyNet, self).__init__()
            self.t1 = Tensor(np.ones((2,3)), ms.float32)
            self.t2 = self.t1
        def construct(self, x, y):
            return self.t1 + y + self.t2
    net = MyNet()
    x = Tensor(np.ones([2,3]), dtype=ms.float32)
    y = Tensor(np.ones([2,3]), dtype=ms.float32)
    out = net(x, y)
    

def test_map_feature():
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.t = 0
        def mul(self, x, y):
            return x * y
        def construct(self, x, y):
            return map(self.mul, x, y)
    net = Net()            
    x = Tensor(np.ones([2,3]), dtype=ms.float32)
    y = Tensor(np.ones([2,3]), dtype=ms.float32)
    out = net(x, y)

def test_parser_map_0002():
    class NetMap0002(nn.Cell):
        def __init__(self):
            super().__init__()
            self.relu = nn.ReLU()
            self.hypermap = C.Map()
        def mul(self, x = 2, y = 4):
            return x * y

        def construct(self, x):
            if map(self.mul) == 8 :
                x = self.relu(x)
            return x
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend", save_graphs=True)
    input_np_x = np.random.randn(2, 3, 4, 5).astype(np.float32)
    input_me_x = Tensor(input_np_x)

    net = NetMap0002()
    out_me = net(input_me_x)


def test_while_forward():
    class MyWhileNet(nn.Cell):
        def __init__(self):
            super().__init__()
            self.max = P.ReduceMax()
        def construct(self, idx, end, x):
            while idx < end:
                part = x[idx, :, :]
                max_num = self.max(part)
                x[idx, :, 0:2] = max_num
            return x
        
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=True)
    net = MyWhileNet()
    idx = Tensor(np.array(0), dtype=ms.int32)
    end = Tensor(np.array(4), dtype=ms.int32)
    x = Tensor(np.random.randn(2, 2, 2).astype(np.float32), dtype=ms.float32)
    out = net(idx, end, x)

def test_while_grad():
    class MyWhileNet(nn.Cell):
        def __init__(self):
            super().__init__()
            self.max = P.ReduceMax()
        def construct(self, idx, end, x):
            while idx < end:
                part = x[idx, :, :]
                max_num = self.max(part)
                x[idx, :, 0:2] = max_num
            return x
    
    class GradNet(nn.Cell):
        def __init__(self, net):
            super(GradNet, self).__init__()
            self.net = net

        def construct(self, *inputs):
            return C.grad_all(self.net)(*inputs)
        
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=True)
    while_net = MyWhileNet()
    net = GradNet(while_net)
    idx = Tensor(np.array(0), dtype=ms.int32)
    end = Tensor(np.array(4), dtype=ms.int32)
    x = Tensor(np.random.randn(2, 2, 2).astype(np.float32), dtype=ms.float32)
    out = net(idx, end, x)




def test_while_with_param_forward():
    class MyWhileNet(nn.Cell):
        def __init__(self):
            super().__init__()
            self.max = P.ReduceMax()
            self.param = Parameter(Tensor(np.arange(2 * 2 * 2).reshape((2, 2, 2)), ms.float32), name="weight")
            self.zero = Tensor(np.zeros(([2,2,2])), ms.float32)
        def construct(self, idx, end, x):
            out = self.zero
            while idx < end:
                part = x[idx, :, :]
                max_num = self.max(part)
                x[idx, :, 0:2] = max_num
                out = out + x + self.param
                idx = idx + 1
            return out
        
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=True)
    net = MyWhileNet()
    idx = Tensor(np.array(0), dtype=ms.int32)
    end = Tensor(np.array(4), dtype=ms.int32)
    x = Tensor(np.random.randn(2, 2, 2).astype(np.float32), dtype=ms.float32)
    out = net(idx, end, x)

def test_while_with_param_grad():
    class MyWhileNet(nn.Cell):
        def __init__(self):
            super().__init__()
            self.max = P.ReduceMax()
            self.param = Parameter(Tensor(np.arange(2 * 2 * 2).reshape((2, 2, 2)), ms.float32), name="weight")
            self.zero = Tensor(np.zeros(([2,2,2])), ms.float32)
        def construct(self, idx, end, x):
            out = self.zero
            while idx < end:
                part = x[idx, :, :]
                max_num = self.max(part)
                x[idx, :, 0:2] = max_num
                out = out + x + self.param
                idx = idx + 1
            return out
    
    class GradNet(nn.Cell):
        def __init__(self, net):
            super(GradNet, self).__init__()
            self.net = net

        def construct(self, *inputs):
            return C.grad_all(self.net)(*inputs)
        
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=True)
    while_net = MyWhileNet()
    net = GradNet(while_net)
    idx = Tensor(np.array(0), dtype=ms.int32)
    end = Tensor(np.array(4), dtype=ms.int32)
    x = Tensor(np.random.randn(2, 2, 2).astype(np.float32), dtype=ms.float32)
    out = net(idx, end, x)


def test_while_with_param_basic_grad():
    class MyWhileNet(nn.Cell):
        def __init__(self):
            super().__init__()
            self.max = P.ReduceMax()
            self.param = Parameter(Tensor(np.arange(2 * 2 * 2).reshape((2, 2, 2)), ms.float32), name="weight")
            self.zero = Tensor(np.zeros(([2,2,2])), ms.float32)
        def construct(self, idx, end, x):
            out = self.zero
            while idx < end:
                out = out + x + self.param
                idx = idx + 1
            return out
    
    class GradNet(nn.Cell):
        def __init__(self, net):
            super(GradNet, self).__init__()
            self.net = net

        def construct(self, *inputs):
            return C.grad_all(self.net)(*inputs)
        
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend", save_graphs=True)
    while_net = MyWhileNet()
    net = GradNet(while_net)
    idx = Tensor(np.array(0), dtype=ms.int32)
    end = Tensor(np.array(4), dtype=ms.int32)
    x = Tensor(np.random.randn(2, 2, 2).astype(np.float32), dtype=ms.float32)
    out = net(idx, end, x)

def test_with_param_if_by_if_forward():
    class MyIfByIfNet(nn.Cell):
        def __init__(self): 
            super().__init__()
            self.max = P.ReduceMax()
            self.param = Parameter(Tensor(np.arange(2 * 2 * 2).reshape((2, 2, 2)), ms.float32), name="weight")
            self.zero = Tensor(np.zeros(([2,2,2])), ms.float32)
            
        def construct(self, a, b, x):
            out = self.zero
            if a < b:
                out = out + x + self.param
            if a == b:
                out = out+ x*3 + self.param
            return out
        
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=True)
    if_net = MyIfByIfNet()
    net = if_net
    idx = Tensor(np.array(0), dtype=ms.int32)
    end = Tensor(np.array(4), dtype=ms.int32)
    x = Tensor(np.random.randn(2, 2, 2).astype(np.float32), dtype=ms.float32)
    out = net(idx, end, x)

def test_with_param_if_by_if_grad():
    class MyIfByIfNet(nn.Cell):
        def __init__(self): 
            super().__init__()
            self.max = P.ReduceMax()
            self.param = Parameter(Tensor(np.arange(2 * 2 * 2).reshape((2, 2, 2)), ms.float32), name="weight")
            self.zero = Tensor(np.zeros(([2,2,2])), ms.float32)
        def construct(self, a, b, x):
            out = self.zero
            if a < b:
                out = out + x + self.param
            if a == b:
                out = out+ x*3 + self.param
            return out
    
    class GradNet(nn.Cell):
        def __init__(self, net):
            super(GradNet, self).__init__()
            self.net = net

        def construct(self, *inputs):
            return C.grad_all(self.net)(*inputs)
        
    #context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=True)
    if_net = MyIfByIfNet()
    net = GradNet(if_net)
    idx = Tensor(np.array(0), dtype=ms.int32)
    end = Tensor(np.array(4), dtype=ms.int32)
    x = Tensor(np.random.randn(2, 2, 2).astype(np.float32), dtype=ms.float32)
    out = net(idx, end, x)

def test_with_param_if_by_if_grad_parameter():
    class MyIfByIfNet(nn.Cell):
        def __init__(self): 
            super().__init__()
            self.max = P.ReduceMax()
            self.param = Parameter(Tensor(np.arange(2 * 2 * 2).reshape((2, 2, 2)), ms.float32), name="weight")
            self.zero = Tensor(np.zeros(([2,2,2])), ms.float32)
        def construct(self, a, b, x):
            out = self.zero
            if a < b:
                out = out + x + self.param * 2
            if a == b:
                out = out+ x*3 + self.param
            return out
    
    class GradNet(nn.Cell):
        def __init__(self, net):
            super(GradNet, self).__init__()
            self.net = net
            self.weights = ParameterTuple(net.trainable_params())
        def construct(self, *inputs):
            return C.grad_by_list(self.net, self.weights)(*inputs)
        
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=True)
    if_net = MyIfByIfNet()
    net = GradNet(if_net)
    idx = Tensor(np.array(0), dtype=ms.int32)
    end = Tensor(np.array(4), dtype=ms.int32)
    x = Tensor(np.random.randn(2, 2, 2).astype(np.float32), dtype=ms.float32)
    out = net(idx, end, x)


def test_with_param_if_by_if_grad_param_excute_null():
    class MyIfByIfNet(nn.Cell):
        def __init__(self): 
            super().__init__()
            self.max = P.ReduceMax()
            self.param = Parameter(Tensor(np.arange(2 * 2 * 2).reshape((2, 2, 2)), ms.float32), name="weight")
            self.zero = Tensor(np.zeros(([2,2,2])), ms.float32)
        def construct(self, a, b, x):
            out = self.zero
            if a < b:
                out = out + x + self.param * 2
            return out
    
    class GradNet(nn.Cell):
        def __init__(self, net):
            super(GradNet, self).__init__()
            self.net = net
            self.weights = ParameterTuple(net.trainable_params())
        def construct(self, *inputs):
            return C.grad_by_list(self.net, self.weights)(*inputs)
        
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=True)
    if_net = MyIfByIfNet()
    net = GradNet(if_net)
    idx = Tensor(np.array(0), dtype=ms.int32)
    end = Tensor(np.array(4), dtype=ms.int32)
    x = Tensor(np.random.randn(2, 2, 2).astype(np.float32), dtype=ms.float32)
    out = net(idx, end, x)

def test_if_by_if_return_inside_grad():
    class MyIfByIfNet(nn.Cell):
        def __init__(self): 
            super().__init__()
            self.max = P.ReduceMax()
            self.param = Parameter(Tensor(np.arange(2 * 2 * 2).reshape((2, 2, 2)), ms.float32), name="weight")
            self.zero = Tensor(np.zeros(([2,2,2])), ms.float32)
        def construct(self, a, b, x):
            out = self.zero
            if a < b:
                return out + x
            if a == b:
                return out
            return out
    class GradNet(nn.Cell):
        def __init__(self, net):
            super(GradNet, self).__init__()
            self.net = net

        def construct(self, *inputs):
            return C.grad_all(self.net)(*inputs)
        
    #context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=True)
    if_net = MyIfByIfNet()
    net = GradNet(if_net)
    idx = Tensor(np.array(0), dtype=ms.int32)
    end = Tensor(np.array(4), dtype=ms.int32)
    x = Tensor(np.random.randn(2, 2, 2).astype(np.float32), dtype=ms.float32)
    out = net(idx, end, x)
