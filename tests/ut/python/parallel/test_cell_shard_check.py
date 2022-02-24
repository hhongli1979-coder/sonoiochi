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
import numpy as np
import pytest

import mindspore as ms
from mindspore import nn, context, Tensor

context.set_context(mode=context.PYNATIVE_MODE)
context.set_auto_parallel_context(device_num=8, parallel_mode="auto_parallel", search_mode="sharding_propagetion")

class NetMul(nn.Cell):
    def __init__(self, strategy=None):
        super().__init__()
        self.mul = P.Mul().shard(strategy)

    def construct(self, x, y):
        return self.mul(x, y)


class NetMatMul(nn.Cell):
    def __init__(self, strategy=None):
        super().__init__()
        self.matmul = P.MatMul().shard(strategy)

    def construct(self, x, y):
        return self.matmul(x, y)

class Net(nn.Cell):
    def __init__(self, in_axes, out_axes):
        super().__init__()
        self.mul_net = NetMul()
        self.matmul_net = NetMatMul()
        self.mul_net.shard(in_axes=in_axes, out_axes=out_axes)

    def construct(self, x, y):
        out1 = self.matmul_net(x, y)
        out2 = self.matmul_net(x, y)
        return self.mul_net(out1, out2)

def cell_shard_execution(in_axes, out_axes, error_log):

    net = Net(in_axes, out_axes)

    x = Tensor(np.ones([128, 128]), dtype=ms.float32)
    y = Tensor(np.ones([128, 128]), dtype=ms.float32)

    with pytest.raises(Exception) as err:
        output = net(x, y)
        assert str(err.value) == error_log


def test_in_axes_numbers_check():
    """
    Feature: shard at cell level
    Description: test primitive ops in cells wrapped by other cells
    Expectation: using batch parallel mode to generate unspecified strategies in primitive ops
    """
    in_axes = ((8, 1), None, (1, 8))
    out_axes = (None,)
    error_log = ""
    cell_shard_execution(in_axes, out_axes, error_log)


def test_out_axes_numbers_check():
    """
    Feature: shard at cell level
    Description: test strategy gen mode while users have specified strategies
    Expectation: for those primitive ops who have users specified strategies, using those strategies;
                 for those who do not, using batch parallel mode to generate strategies
    """
    in_axes = ((8, 1), None)
    out_axes = (None, (8, 1))
    error_log = ""
    cell_shard_execution(in_axes, out_axes, error_log)

def test_in_axes_dimension_check():
    """
    Feature: shard at cell level
    Description: test strategy gen mode while users have specified strategies
    Expectation: for those primitive ops who have users specified strategies, using those strategies;
                 for those who do not, using batch parallel mode to generate strategies
    """
    in_axes = ((8, 1, 1), None)
    out_axes = (None, (8, 1))
    error_log = ""
    cell_shard_execution(in_axes, out_axes, error_log)

def test_out_axes_dimension_check():
    """
    Feature: shard at cell level
    Description: test strategy gen mode while users have specified strategies
    Expectation: for those primitive ops who have users specified strategies, using those strategies;
                 for those who do not, using batch parallel mode to generate strategies
    """
    in_axes = ((8, 1), None)
    out_axes = ((8, 1, 1),)
    error_log = ""
    cell_shard_execution(in_axes, out_axes, error_log)

def test_in_axes_format_check():
    """
    Feature: shard at cell level
    Description: test strategy gen mode while users have specified strategies
    Expectation: for those primitive ops who have users specified strategies, using those strategies;
                 for those who do not, using batch parallel mode to generate strategies
    """
    in_axes = ([8, 1], None)
    out_axes = (None,)
    error_log = ""
    cell_shard_execution(in_axes, out_axes, error_log)
