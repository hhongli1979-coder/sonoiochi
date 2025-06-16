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
""" tests_custom_pyboost_ascend """

import numpy as np
import mindspore as ms
from mindspore.nn import Cell
from mindspore.ops import CustomOpBuilder


# from tests.mark_utils import arg_mark


class MyNet(Cell):
    def __init__(self):
        super().__init__()
        self.my_ops = CustomOpBuilder("my_ops", ['jit_test_files/graph_aclnn_mul.cpp'], backend="Ascend").load()

    def construct(self, x, y):
        return self.my_ops.npu_mul(x, y)


def test_pyboost_aclnn():
    """
    Feature: CustomOpBuilder.
    Description: Custom aclnn op.
    Expectation: success.
    """

    ms.set_device("Ascend")
    ms.set_context(mode=ms.GRAPH_MODE, save_graphs=True, save_graphs_path="./graphs")
    x = np.random.rand(4, 5).astype(np.float32)
    net = MyNet()
    output = net(ms.Tensor(x), ms.Tensor(x))
    print(output)


class SwapNet(Cell):
    def __init__(self):
        super().__init__()
        self.my_ops = CustomOpBuilder("my_ops", ['jit_test_files/graph_cpu_swap.cpp'], backend="Ascend").load()

    def construct(self, x, y, z, k):
        return self.my_ops.cpu_swap(x, y, z, k)


def test_graph_swap():
    """
    Feature: CustomOpBuilder.
    Description: Custom aclnn op.
    Expectation: success.
    """

    ms.set_device("CPU")
    ms.set_context(mode=ms.GRAPH_MODE, save_graphs=True, save_graphs_path="./graphs")
    x = ms.Tensor(np.random.rand(4, 5).astype(np.int32))
    y = ms.Tensor(np.ones((4, 5)).astype(np.int32))
    print(x.asnumpy())
    net = SwapNet()
    output = net(x, y, 10, 5)
    print(x.asnumpy())
    print(output)


# test_pyboost_aclnn()
test_graph_swap()
