# Copyright 2024 Huawei Technologies Co., Ltd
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
# limitations under the License

import numpy as np

import mindspore as ms
from mindspore import Tensor, Parameter, nn
from mindspore.ops import operations as P
from mindspore.ops import composite as C
from tests.ut.python.ops.test_math_ops import VirtualLoss
from mindspore.parallel.shard import Layout
from mindspore.common.api import _cell_graph_executor
from parallel.utils.utils import ParallelValidator
from parallel.auto_parallel_interface._utils import init_hccl, set_parallel_mode


grad_all = C.GradOperation(get_all=True)

class GradWrap(nn.Cell):
    def __init__(self, network):
        super(GradWrap, self).__init__()
        self.network = network

    def construct(self, y):
        return grad_all(self.network)(y)


class NetWithLoss(nn.Cell):
    def __init__(self, network):
        super(NetWithLoss, self).__init__()
        self.loss = VirtualLoss()
        self.network = network

    def construct(self, y):
        predict = self.network(y)
        return self.loss(predict)


class Net3(nn.Cell):
    def __init__(self, weight, in_layout1, in_layout2):
        super().__init__()
        self.matmul1 = P.BatchMatMul().shard(in_strategy=in_layout2)
        self.gelu = P.GeLU().shard(in_strategy=in_layout1)
        self.w = Parameter(weight, "w1")

    def construct(self, y):
        out1 = self.gelu(y)
        out1 = self.matmul1(out1, self.w)
        return out1


def test_layout_extend_moe_enable_alltoall_true():
    """
    Feature: test layout extend, enable_alltoall is true
    Description: dev_num is 16, modify MOE.
    Expectation: compile success, validation pass
    """
    layout = Layout((2, 2, 4), ("vp", "dp", "mp"))
    layout1 = (layout("None", ("dp", "vp"), "None"),)
    layout2 = (layout(("dp", "vp"), "None", "None"), layout(("dp", "vp"), "None", "mp"))
    x1 = Tensor(np.ones([8, 1024, 1024]), dtype=ms.float32)
    w1 = Tensor(np.ones([8, 1024, 1024]), dtype=ms.float32)
    net = GradWrap(NetWithLoss(Net3(w1, layout1, layout2)))
    net.set_train()

    # set auto_parallel
    init_hccl(global_rank=0, device_num=16)
    parallel_config = {"parallel_mode": "semi_auto", "dataset_strategy": "full_batch", 'enable_alltoall': True}
    net = set_parallel_mode(net, parallel_config)

    phase, _ = _cell_graph_executor.compile(net, x1)

    # validation
    validator = ParallelValidator(net, phase)
    assert validator.check_parameter_shape('network.network.network.w', [2, 1024, 256])
    assert validator.check_node_attrs('AlltoAll-0', {'comm_reuse': True})


def test_layout_extend_moe_enable_alltoall_false():
    """
    Feature: test layout extend, enable_alltoall is False
    Description: dev_num is 16, modify MOE.
    Expectation: compile success, raise validation exception for check_node_attrs of AlltoAll
    """
    layout = Layout((2, 2, 4), ("vp", "dp", "mp"))
    layout1 = (layout("None", ("dp", "vp"), "None"),)
    layout2 = (layout(("dp", "vp"), "None", "None"), layout(("dp", "vp"), "None", "mp"))
    x1 = Tensor(np.ones([8, 1024, 1024]), dtype=ms.float32)
    w1 = Tensor(np.ones([8, 1024, 1024]), dtype=ms.float32)
    net = GradWrap(NetWithLoss(Net3(w1, layout1, layout2)))
    net.set_train()

    # set auto_parallel
    init_hccl(global_rank=0, device_num=16)
    parallel_config = {"parallel_mode": "semi_auto", "dataset_strategy": "full_batch", 'enable_alltoall': False}
    net = set_parallel_mode(net, parallel_config)

    phase, _ = _cell_graph_executor.compile(net, x1)

    # validation
    validator = ParallelValidator(net, phase)
    assert validator.check_parameter_shape('network.network.network.w', [2, 1024, 256])
    assert validator.check_node_attrs('AlltoAll-0', {'comm_reuse': True}) is False
