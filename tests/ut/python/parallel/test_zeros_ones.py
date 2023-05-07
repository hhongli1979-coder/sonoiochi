# Copyright 2023 Huawei Technologies Co., Ltd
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

import mindspore as ms
from mindspore import context
from mindspore.nn import Cell
from mindspore.ops import operations as P

from parallel.utils.utils import ParallelValidator, compile_net


def setup_function():
    context.set_auto_parallel_context(dataset_strategy="full_batch")


class Net(Cell):
    def __init__(self, strategy=None):
        super(Net, self).__init__()
        self.np_op = P.Ones().shard(strategy)
        self.dtype = ms.float16

    def construct(self, shape):
        out = self.np_op(shape, self.dtype)
        return out


def test_zeros_ones_auto_parallel():
    """
    Features: test Zeros/Ones auto parallel
    Description: auto parallel
    Expectation: compile success
    """
    context.set_auto_parallel_context(parallel_mode="auto_parallel", device_num=8, global_rank=0)
    net = Net()
    shape = (24, 32, 4096, 4096)
    compile_net(net, shape)


def test_zeros_ones_data_parallel():
    """
    Features: test Zeros/Ones data parallel
    Description: data parallel
    Expectation: compile success
    """
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=1)
    net = Net()
    shape = (24, 32, 4096, 4096)
    phase = compile_net(net, shape)

    validator = ParallelValidator(net, phase)


def test_zeros_ones_model_parallel():
    """
    Features: test Zeros/Ones model parallel
    Description: model parallel
    Expectation: compile success
    """
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=5)
    shape = (24, 32, 4096, 4096)
    strategy = ((2, 2),)
    net = Net(strategy)
    phase = compile_net(net, shape)
    validator = ParallelValidator(net, phase)
