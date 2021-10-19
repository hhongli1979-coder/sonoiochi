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
import pytest
import numpy as np
import mindspore as ms
import mindspore.context as context
from mindspore import Tensor, Parameter
import mindspore.nn as nn
from mindspore.common.api import _cell_graph_executor
from mindspore.nn import TrainOneStepCell, Momentum
from mindspore.ops import operations as P
from mindspore.ops.operations.comm_ops import NeighborExchangeV2

_w1 = Tensor(np.ones([1,1,32, 32]), dtype=ms.float32)
_x1 = Tensor(np.ones([1,1,32, 16]), dtype=ms.float32)
_x2 = Tensor(np.ones([1,1,16, 32]), dtype=ms.float32)


def compile_net(net):
    context.set_context(mode=context.GRAPH_MODE)
    optimizer = Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)
    train_net = TrainOneStepCell(net, optimizer)
    train_net.set_train()
    _cell_graph_executor.compile(train_net, _x1, _x2)


def test_NeighborExchangeV2_single_input_success():
    """
    Feature: NeighborExchangeV2
    Description: one inputs and one outputs, with valid arguments
    Expectation: success
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class MatMulNet(nn.Cell):
        def __init__(self, weight1):
            super(MatMulNet, self).__init__()
            self.matmul = P.MatMul()
            self.mul = P.Mul()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1], 
                                                send_lens=[0,1,0,0],
                                                recv_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1],
                                                recv_lens=[0,1,0,0],data_format="NCHW")
            self.weight1 = Parameter(weight1, "w1")

        def construct(self, x1, x2):
            out = self.matmul(x1, x2)
            out = self.mul(out, self.weight1)
            out = self.alltoallv(out)
            return out[0]

    net = MatMulNet(_w1)
    compile_net(net)


def test_NeighborExchangeV2_empty_send_success():
    """
    Feature: NeighborExchangeV2
    Description: empty inputs, with valid arguments
    Expectation: success
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1,-1,-1,-1,-1,-1,-1,-1], send_lens=[1,2,3,4],
                                                recv_rank_ids=[-1,-1,-1,-1,1,-1,-1,-1], recv_lens=[0,1,0,0],
                                                data_format="NCHW")

        def construct(self, x1):
            out = self.alltoallv(x1)
            return out

    net = Net()
    _cell_graph_executor.compile(net, _x1)


def test_NeighborExchangeV2_empty_recv_success():
    """
    Feature: NeighborExchangeV2
    Description: empty outputs, with valid arguments
    Expectation: success
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1,-1,-1,-1,1,-1,-1,-1], send_lens=[0,1,0,0],
                                               recv_rank_ids=[-1,-1,-1,-1,-1,-1,-1,-1], recv_lens=[1,2,3,4],
                                               data_format="NCHW")

        def construct(self, x1):
            self.alltoallv(x1)
            return x1

    net = Net()
    _cell_graph_executor.compile(net, _x1)


def test_NeighborExchangeV2_empty_send_empty_recv_success():
    """
    Feature: NeighborExchangeV2
    Description: empty inputs and empty outputs, with valid arguments
    Expectation: success
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1,-1,-1,-1,-1,-1,-1,-1], send_lens=[0,1,0,0],
                                               recv_rank_ids=[-1,-1,-1,-1,-1,-1,-1,-1], recv_lens=[1,2,3,4],
                                               data_format="NCHW")

        def construct(self, x1):
            self.alltoallv()
            return x1

    net = Net()
    _cell_graph_executor.compile(net, _x1)

def test_NeighborExchangeV2_invalid_dataformat_failed():
    """
    Feature: NeighborExchangeV2
    Description: data_format should be NCHW, but gives NHWC
    Expectation: throw ValueError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1], 
                                                send_lens=[0,1,0,0],
                                                recv_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1],
                                                recv_lens=[0,1,0,0],data_format="NHWC")

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(ValueError):
        _cell_graph_executor.compile(net, _x1)

def test_NeighborExchangeV2_invalid_sendrankids_size_failed():
    """
    Feature: NeighborExchangeV2
    Description: send_rank_ids size should be 8, but gives 5
    Expectation: throw ValueError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1], 
                                                send_lens=[0,1,0,0],
                                                recv_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1],
                                                recv_lens=[0,1,0,0],data_format="NCHW")

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(ValueError):
        _cell_graph_executor.compile(net, _x1)

def test_NeighborExchangeV2_invalid_recvrankids_size_failed():
    """
    Feature: NeighborExchangeV2
    Description: recv_rank_ids size should be 8, but gives 5
    Expectation: throw ValueError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1], 
                                                send_lens=[0,1,0,0],
                                                recv_rank_ids=[-1, -1, -1, -1, 1],
                                                recv_lens=[0,1,0,0],data_format="NCHW")

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(ValueError):
        _cell_graph_executor.compile(net, _x1)

def test_NeighborExchangeV2_invalid_sendlens_size_failed():
    """
    Feature: NeighborExchangeV2
    Description: send_lens size should be 4, but gives 5
    Expectation: throw ValueError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1], 
                                                send_lens=[0,1,0,0,2],
                                                recv_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1],
                                                recv_lens=[0,1,0,0],data_format="NCHW")

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(ValueError):
        _cell_graph_executor.compile(net, _x1)

def test_NeighborExchangeV2_invalid_recvlens_size_failed():
    """
    Feature: NeighborExchangeV2
    Description: recv_lens size should be 4, but gives 5
    Expectation: throw ValueError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1], 
                                                send_lens=[0,1,0,0],
                                                recv_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1],
                                                recv_lens=[0,1,0,0,2],data_format="NCHW")

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(ValueError):
        _cell_graph_executor.compile(net, _x1)

def test_NeighborExchangeV2_invalid_input_size_failed():
    """
    Feature: NeighborExchangeV2
    Description: input should be one tensor, but gives 2
    Expectation: throw ValueError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1], 
                                                send_lens=[0,1,0,0],
                                                recv_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1],
                                                recv_lens=[0,1,0,0],data_format="NCHW")

        def construct(self, x1, x2):
            out = self.alltoallv(x1, x2)
            return out[0]

    net = Net()
    with pytest.raises(ValueError):
        _cell_graph_executor.compile(net, _x1, _x2)

def test_NeighborExchangeV2_invalid_rankids_failed():
    """
    Feature: NeighborExchangeV2
    Description: send and recv rank_ids should not beyond real rank_id, given 8 device, use 9 rankid
    Expectation: throw ValueError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 9, -1, -1, -1], 
                                                send_lens=[0,1,0,0],
                                                recv_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1],
                                                recv_lens=[0,1,0,0],data_format="NCHW")

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(ValueError):
        _cell_graph_executor.compile(net, _x1)



def test_NeighborExchangeV2_send_rank_ids_diff_with_recv_rank_ids_failed():
    """
    Feature: NeighborExchangeV2
    Description: when all send and recv, send_rank_ids should be equal to recv_rank_ids, give diff
    Expectation: throw Exception
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1], 
                                                send_lens=[0,1,0,0],
                                                recv_rank_ids=[-1, -1, -1, 1, 1, -1, -1, -1],
                                                recv_lens=[0,1,0,0],data_format="NCHW")

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(ValueError):
        _cell_graph_executor.compile(net, _x1)

def test_NeighborExchangeV2_attr_check_send_rank_ids_is_tuple_failed():
    """
    Feature: NeighborExchangeV2
    Description: send_rank_ids should be list, but a tuple is given
    Expectation: throw TypeError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=(-1, -1, -1, -1, 1, -1, -1, -1), 
                                                send_lens=[0,1,0,0],
                                                recv_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1],
                                                recv_lens=[0,1,0,0],data_format="NCHW")

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(TypeError):
        _cell_graph_executor.compile(net, _x1)

def test_NeighborExchangeV2_attr_check_send_lens_is_tuple_failed():
    """
    Feature: NeighborExchangeV2
    Description: send_lens should be list, but a tuple is given
    Expectation: throw TypeError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1], 
                                                send_lens=(0,1,0,0),
                                                recv_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1],
                                                recv_lens=[0,1,0,0],data_format="NCHW")

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(TypeError):
        _cell_graph_executor.compile(net, _x1)

def test_NeighborExchangeV2_attr_check_recv_rank_ids_is_tuple_failed():
    """
    Feature: NeighborExchangeV2
    Description: recv_rank_ids should be list, but a tuple is given
    Expectation: throw TypeError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1], 
                                                send_lens=[0,1,0,0],
                                                recv_rank_ids=(-1, -1, -1, -1, 1, -1, -1, -1),
                                                recv_lens=[0,1,0,0],data_format="NCHW")

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(TypeError):
        _cell_graph_executor.compile(net, _x1)

def test_NeighborExchangeV2_attr_check_recv_lens_is_tuple_failed():
    """
    Feature: NeighborExchangeV2
    Description: recv_lens should be list, but a tuple is given
    Expectation: throw TypeError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1], 
                                                send_lens=[0,1,0,0],
                                                recv_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1],
                                                recv_lens=(0,1,0,0),data_format="NCHW")

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(TypeError):
        _cell_graph_executor.compile(net, _x1)


def test_NeighborExchangeV2_attr_check_send_rank_ids_is_float_failed():
    """
    Feature: NeighborExchangeV2
    Description: send_rank_ids should be int, but float is given
    Expectation: throw TypeError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1.0, -1, -1, -1], 
                                                send_lens=[0,1,0,0],
                                                recv_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1],
                                                recv_lens=[0,1,0,0],data_format="NCHW")

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(TypeError):
        _cell_graph_executor.compile(net, _x1)

def test_NeighborExchangeV2_attr_check_send_lens_is_float_failed():
    """
    Feature: NeighborExchangeV2
    Description: send_rank_ids should be int, but float is given
    Expectation: throw TypeError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1], 
                                                send_lens=[0,1.0,0,0],
                                                recv_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1],
                                                recv_lens=[0,1,0,0],data_format="NCHW")

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(TypeError):
        _cell_graph_executor.compile(net, _x1)
  
def test_NeighborExchangeV2_attr_check_recv_rank_ids_is_float_failed():
    """
    Feature: NeighborExchangeV2
    Description: send_rank_ids should be int, but float is given
    Expectation: throw TypeError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1], 
                                                send_lens=[0,1,0,0],
                                                recv_rank_ids=[-1, -1, -1, -1, 1.0, -1, -1, -1],
                                                recv_lens=[0,1,0,0],data_format="NCHW")

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(TypeError):
        _cell_graph_executor.compile(net, _x1)

def test_NeighborExchangeV2_attr_check_recv_lens_is_float_failed():
    """
    Feature: NeighborExchangeV2
    Description: send_rank_ids should be int, but float is given
    Expectation: throw TypeError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1], 
                                                send_lens=[0,1,0,0],
                                                recv_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1],
                                                recv_lens=[0,1.0,0,0],data_format="NCHW")

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(TypeError):
        _cell_graph_executor.compile(net, _x1)

def test_NeighborExchangeV2_attr_check_recv_lens_is_float_failed():
    """
    Feature: NeighborExchangeV2
    Description: send_rank_ids should be int, but float is given
    Expectation: throw TypeError
    """
    context.set_auto_parallel_context(device_num=8, global_rank=0)

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.alltoallv = NeighborExchangeV2(send_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1], 
                                                send_lens=[0,1,0,0],
                                                recv_rank_ids=[-1, -1, -1, -1, 1, -1, -1, -1],
                                                recv_lens=[0,1,0,0],data_format="NCHW", group=("str",))

        def construct(self, x):
            out = self.alltoallv(x)
            return out[0]

    net = Net()
    with pytest.raises(TypeError):
        _cell_graph_executor.compile(net, _x1)