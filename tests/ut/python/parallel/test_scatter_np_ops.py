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
""" test scatter update """
import numpy as np
import pytest
import mindspore.nn as nn
from mindspore import Tensor, Model, Parameter
from mindspore.ops import operations as P
from mindspore import context
from mindspore.common.api import _cell_graph_executor
from parallel.utils.utils import ParallelValidator

scatter_nd_ops_map = {"Add" : P.ScatterNdAdd(), "Mul" : P.ScatterNdMul(), "Sub" : P.ScatterNdSub()}

class Net(nn.Cell):
    """Net definition"""
    def __init__(self, strategy1=None, strategy2=None, ops_type="Add"):
        super(Net, self).__init__()
        self.inputs = Parameter(Tensor(np.ones([32, 64, 128]).astype(np.float32)), "input")
        self.indices = Tensor(np.ones([4, 2]).astype(np.int32))
        self.updates = Tensor(np.ones([4, 128]).astype(np.float32))
        self.scatter_ops = scatter_nd_ops_map[ops_type].shard(strategy1)
        self.add = P.TensorAdd().shard(strategy2)
        self.relu = P.ReLU()

    def construct(self, x):
        out = self.scatter_ops(self.inputs, self.indices, self.updates)
        out = self.add(x, out)
        out = self.relu(out)
        return out

class Net1(nn.Cell):
    """Net definition"""
    def __init__(self, strategy1=None, strategy2=None, ops_type="Add"):
        super(Net1, self).__init__()
        self.inputs = Parameter(Tensor(np.ones([32, 64, 128]).astype(np.float32)), "input")
        self.indices = Tensor(np.ones([4, 3]).astype(np.int32))
        self.updates = Tensor(np.ones([4]).astype(np.float32))
        self.scatter_ops = scatter_nd_ops_map[ops_type].shard(strategy1)
        self.add = P.TensorAdd().shard(strategy2)
        self.relu = P.ReLU()

    def construct(self, x):
        out = self.scatter_ops(self.inputs, self.indices, self.updates)
        out = self.add(x, out)
        out = self.relu(out)
        return out

def compile_net(net, *inputs):
    net.set_auto_parallel()
    net.set_train(False)
    phase, _ = _cell_graph_executor.compile(net, *inputs, auto_parallel_mode=True)
    context.reset_auto_parallel_context()
    return phase

def test_scatter_nd_add():
    """
    Feature: distribute operator scatter_nd_add in auto parallel.
    Description: scatter_nd_add net with sharding updating strategy in semi auto parallel.
    Expectation: assert ok.
    """
    context.set_context(mode=context.GRAPH_MODE)
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, full_batch=True)
    inputs = Tensor(np.ones([32, 64, 128]).astype(np.float32))
    strategy1 = ((1, 2, 4), (1, 1), (1, 1, 2, 4))
    strategy2 = ((1, 2, 4), (1, 2, 4))
    net = Net(strategy1, strategy2)
    phase = compile_net(net, inputs)
    validator = ParallelValidator(net, phase)
    # check layout
    inputs_expect_layout = ([8], [2, 1, 0], [32, 32, 32], 0, True, '')
    assert validator.check_parameter_layout('inputs', inputs_expect_layout)



def test_scatter_nd_wrong_strategy():
    """
    Feature: distribute operator scatter_nd_add in auto parallel.
    Description: scatter_nd_add net with wrong strategy in semi auto parallel.
    Expectation: raise runtime error.
    """
    context.set_context(mode=context.GRAPH_MODE)
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, full_batch=True)
    inputs = Tensor(np.ones([32, 64, 128]).astype(np.float32))
    strategy1 = ((1, 2, 4), (1, 1), (1, 1, 4, 2))
    strategy2 = ((1, 2, 4), (1, 2, 4))
    net = Net(strategy1, strategy2)
    model = Model(net)
    with pytest.raises(RuntimeError):
        model.predict(inputs)
    context.reset_auto_parallel_context()


def test_scatter_nd_sub():
    """
    Feature: distribute operator scatter_nd_sub in auto parallel.
    Description: scatter_nd_add net with sharding input gather dims in semi auto parallel.
    Expectation: assert ok.
    """
    context.set_context(mode=context.GRAPH_MODE)
    context.set_auto_parallel_context(parallel_mode="auto_parallel", device_num=8, full_batch=True)
    inputs = Tensor(np.ones([32, 64, 128]).astype(np.float32))
    strategy1 = ((2, 2, 2), (1, 1), (1, 2, 2, 2))
    strategy2 = ((2, 2, 2), (2, 2, 2))
    net = Net1(strategy1, strategy2, ops_type="Sub")
    phase = compile_net(net, inputs)
    validator = ParallelValidator(net, phase)
    # check layout
    inputs_expect_layout = ([8], [2, 1, 0], [16, 32, 64], 0, True, '')
    assert validator.check_parameter_layout('inputs', inputs_expect_layout)
    # check sub_graph
    sub_graph = {
        'TensorScatterUpdate-0': ['Reshape-3', 'Stack-0', 'Minimum-0'],
        'Equal-0': ['Sub-0', 'Minimum-0'],
        'ROIAlign-0': ['Reshape-1', 'TensorScatterUpdate-0'],
        'Mul-0': ['ROIAlign-0', 'ExpandDims-2'],
        'AllReduce-0': ['Mul-0']
    }
    assert validator.check_graph_structure(sub_graph)

def test_scatter_nd_mul():
    """
    Feature: distribute operator scatter_nd_mul in auto parallel.
    Description: scatter_nd_add net with sharding input gather dims and tables in semi auto parallel.
    Expectation: assert ok.
    """
    context.set_context(mode=context.GRAPH_MODE)
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, full_batch=True)
    inputs = Tensor(np.ones([32, 64, 128]).astype(np.float32))
    strategy1 = ((2, 2, 2), (1, 1), (1, 2, 2, 2))
    strategy2 = ((2, 2, 2), (2, 2, 2))
    net = Net(strategy1, strategy2, ops_type="Sub")
    phase = compile_net(net, inputs)
    validator = ParallelValidator(net, phase)
    # check layout
    inputs_expect_layout = ([8], [2, 1, 0], [32, 32, 64], 0, True, '')
    assert validator.check_parameter_layout('inputs', inputs_expect_layout)
    # check sub_graph
    sub_graph = {
        'TensorScatterUpdate-0': ['Reshape-3', 'Stack-0', 'Minimum-0'],
        'Equal-0': ['Sub-0', 'Minimum-0'],
        'ROIAlign-0': ['Reshape-1', 'TensorScatterUpdate-0'],
        'Mul-0': ['ROIAlign-0', 'ExpandDims-2'],
        'AllReduce-0': ['Mul-0']
    }
    assert validator.check_graph_structure(sub_graph)
