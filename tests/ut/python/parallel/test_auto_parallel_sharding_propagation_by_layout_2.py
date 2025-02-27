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

import numpy as np
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor, Parameter, context
from mindspore.ops import operations as P
from mindspore.ops import composite as C
from mindspore.parallel.shard import Layout
from tests.ut.python.ops.test_math_ops import VirtualLoss
from parallel.utils.utils import check_layout_config
from parallel.utils.utils import compile_net

grad_all = C.GradOperation(get_all=True)


class NetWithLoss(nn.Cell):
    def __init__(self, network):
        super(NetWithLoss, self).__init__()
        self.loss = VirtualLoss()
        self.network = network

    def construct(self, x, y):
        predict = self.network(x, y)
        return self.loss(predict)


class GradWrap(nn.Cell):
    def __init__(self, network):
        super(GradWrap, self).__init__()
        self.network = network

    def construct(self, x, y):
        return grad_all(self.network)(x, y)


class CommNet1(nn.Cell):
    def __init__(self, strategy1=None, strategy2=None):
        super().__init__()
        self.relu1 = P.ReLU()
        if strategy1:
            self.relu1.shard(strategy1)
        self.relu2 = P.ReLU()
        if strategy2:
            self.relu2.shard(strategy2)
        self.add = P.Add()

    def construct(self, x, y):
        out = self.relu1(x)
        out = self.add(out, y)
        out = self.relu2(out)
        return out


def compile_graph(net, x, y):
    net.set_train()
    phase = compile_net(net, x, y)
    return phase


def test_sharding_propagation_by_layout():
    """
    Feature: sharding propagation support Layout propagation
    Description: Testing propagating layout for elementwise op
    Expectation: Assert successfully.
    """
    context.reset_auto_parallel_context()
    ir_graph_path = f"./ir/test_sharding_propagation_by_layout"
    context.set_context(save_graphs=True, save_graphs_path=ir_graph_path)
    context.set_auto_parallel_context(parallel_mode="auto_parallel", device_num=16, global_rank=0,
                                      search_mode="sharding_propagation")
    layout = Layout((4, 2, 2, 2), ("dp", "mp", "sp", "interleaved_parallel"))
    in_layout1 = (layout("dp", ("mp", "interleaved_parallel")),)
    net = GradWrap(NetWithLoss(CommNet1(strategy1=in_layout1)))
    x = Tensor(np.ones([32, 64]), dtype=ms.float32)
    y = Tensor(np.ones([32, 64]), dtype=ms.float32)
    compile_graph(net, x, y)
    file_path = f"{ir_graph_path}/rank_0/step_parallel_begin_*"
    para1 = "%4(out) = PrimFunc_Add(%2, %3)"
    in_stra_cfg1 = ("in_strategy: ((4, 2), (4, 2))")
    in_layout_cfg1 = (
        "in_layout: ({'device_matrix': (4, 2, 2), 'tensor_map': (2, 1)},"
        " {'device_matrix': (4, 2, 2), 'tensor_map': (2, 1)})"
    )
    out_layout_cfg1 = ("out_layout: ({'device_matrix': (4, 2, 2), 'tensor_map': (2, 1)})")
    para2 = "%5(out) = PrimFunc_ReLU(%4)"
    in_layout_cfg2 = ("in_layout: ({'device_matrix': (4, 2, 2), 'tensor_map': (2, 1)})")
    out_layout_cfg2 = ("out_layout: ({'device_matrix': (4, 2, 2), 'tensor_map': (2, 1)})")

    check_layout_config(para1, file_path, in_stra_cfg1, in_layout_cfg1, out_layout_cfg1)
    check_layout_config(para2, file_path, in_layout_cfg2, out_layout_cfg2)


class CommNet2(nn.Cell):
    def __init__(self, matmul_size_1=(32, 64), matmul_size_2=(64, 64), bias_size=(64,)):
        super().__init__()
        self.matmul1 = P.MatMul()
        self.mul_weight_1 = Parameter(Tensor(np.full(matmul_size_1, 0.1, dtype=np.float32)), name="mul_weight_1")
        self.matmul2 = P.MatMul()
        self.mul_weight_2 = Parameter(Tensor(np.full(matmul_size_2, 0.2, dtype=np.float32)), name="mul_weight_2")

        self.add = P.Add()
        self.pow = P.Pow()
        self.div = P.Div()

        self.add_bias = Parameter(Tensor(np.full(bias_size, 0.6, dtype=np.float32)), name="add_bias")

    def construct(self, inputs):
        x = self.matmul1(inputs, self.mul_weight_1)
        x = self.add(x, self.add_bias)
        x = self.pow(x, 4)
        x = self.matmul2(x, self.mul_weight_2)
        x = self.div(x, 2)
        return x


def test_sharding_propagation_with_layout_001():
    """
    Feature: sharding propagation support Layout propagation
    Description: Testing propagating layout for MatMul without interleaved parallel
    Expectation: Assert successfully.
    """
    context.reset_auto_parallel_context()
    ir_graph_path = f"./ir/test_sharding_propagation_with_layout_001_graphs"
    context.set_context(save_graphs=True, save_graphs_path=ir_graph_path)
    context.set_auto_parallel_context(parallel_mode="auto_parallel", device_num=8, search_mode="sharding_propagation")
    net_parallel = CommNet2()
    layout = Layout((2, 2, 2), ("dp", "mp", "sp"))
    in_strategy = (layout("dp", "mp"), layout("mp", "sp"))
    net_parallel.matmul2.shard(in_strategy=in_strategy)
    inputs = Tensor(np.full((256, 32), 0.1, dtype=np.float32))
    compile_net(net_parallel, inputs)
    file_path = f"{ir_graph_path}/rank_0/step_parallel_begin_*"
    para1 = "%9(x) = PrimFunc_Div"
    in_layout_cfg1 = (
        "in_layout: ({'device_matrix': (2, 2, 2), 'tensor_map': (2, 0)},"
        "{'device_matrix': (2, 2, 2), 'tensor_map': ()})"
    )
    out_layout_cfg1 = ("out_layout: ({'device_matrix': (2, 2, 2), 'tensor_map': (2, 0)})")
    check_layout_config(para1, file_path, in_layout_cfg1, out_layout_cfg1)


def test_parallel_sharding_propagation_with_layout_002():
    """
    Feature: sharding propagation support Layout propagation
    Description: Testing propagating layout for MatMul with interleaved parallel
    Expectation: Assert successfully.
    """
    context.reset_auto_parallel_context()
    ir_graph_path = f"./ir/test_sharding_propagation_with_layout_002_graphs"
    context.set_context(save_graphs=True, save_graphs_path=ir_graph_path)
    context.set_auto_parallel_context(parallel_mode="auto_parallel", device_num=8, search_mode="sharding_propagation")
    net_parallel = CommNet2()
    layout = Layout((2, 2, 2, 2), ("dp", "mp", "sp", "interleaved_parallel"))
    in_strategy = (layout(("dp", "interleaved_parallel"), "mp"), layout("mp", "sp"))
    net_parallel.matmul2.shard(in_strategy=in_strategy)
    inputs = Tensor(np.full((256, 32), 0.1, dtype=np.float32))
    compile_net(net_parallel, inputs)
    file_path = f"{ir_graph_path}/rank_0/step_parallel_begin_*"
    in_layout_cfg1 = (
        "in_layout: ({'device_matrix': (2, 2, 2, 1), 'tensor_map': (3, 0, 1)},"
        "{'device_matrix': (2, 2, 2, 1), 'tensor_map': ()})"
    )
    out_layout_cfg1 = ("out_layout: ({'device_matrix': (2, 2, 2, 1), 'tensor_map': (3, 0, 1)})")
    para1 = "%9(x) = PrimFunc_Div"
    check_layout_config(para1, file_path, in_layout_cfg1, out_layout_cfg1)


def test_parallel_sharding_propagation_with_layout_003():
    """
    Feature: sharding propagation support Layout propagation
    Description: Testing propagating layout for MatMul with duplicated dimension
    Expectation: Assert successfully.
    """
    context.reset_auto_parallel_context()
    ir_graph_path = f"./ir/test_sharding_propagation_with_layout_003_graphs"
    context.set_context(save_graphs=True, save_graphs_path=ir_graph_path)
    context.set_auto_parallel_context(parallel_mode="auto_parallel", device_num=8, search_mode="sharding_propagation")
    net_parallel = CommNet2()
    layout = Layout((2, 2, 2, 2), ("dp", "mp", "sp", "interleaved_parallel"))
    in_strategy = (layout(("dp", "interleaved_parallel"), "mp"), layout("mp", "sp"))
    net_parallel.matmul2.shard(in_strategy=in_strategy)
    inputs = Tensor(np.full((256, 32), 0.1, dtype=np.float32))
    compile_net(net_parallel, inputs)
    file_path = f"{ir_graph_path}/rank_0/step_parallel_begin_*"
    in_layout_cfg1 = (
        "in_layout: ({'device_matrix': (2, 2, 2, 1), 'tensor_map': (3, 0, 1)},"
        "{'device_matrix': (2, 2, 2, 1), 'tensor_map': ()})"
    )
    out_layout_cfg1 = ("out_layout: ({'device_matrix': (2, 2, 2), 'tensor_map': (2, -1, 0)})")
    para1 = "%9(x) = PrimFunc_Div"
    check_layout_config(para1, file_path, in_layout_cfg1, out_layout_cfg1)
