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
# limitations under the License.
# ============================================================================

"""test lccl allreduce performance with 8p"""

import numpy as np
import time
import argparse

import mindspore as ms
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.common.initializer import initializer
from mindspore.common.parameter import Parameter
from mindspore.communication.management import init, HCCL_WORLD_COMM_GROUP, get_rank, get_group_size
from mindspore.ops import operations as P

parser = argparse.ArgumentParser()
parser.add_argument("--buff_size", type=int, default=10)
parser.add_argument("--coll", type=str, default='lccl')
args, _ = parser.parse_known_args()
buff_size = args.buff_size
coll = args.coll

context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')

init()
rank = get_rank()
size = get_group_size()
buff_size = buff_size * 1024 * 1024
# x1 = np.ones([3, 1, 3, 3]).astype(np.float32) * 0.01 * (rank + 1)
# inputs = [
#     buff_size,
#     buff_size * 2,
#     buff_size * 4,
#     buff_size * 8,
#     buff_size * 16,
#     buff_size * 32,
#     buff_size * 64,
#     buff_size * 128,
#     buff_size * 256,
#     buff_size * 512,
# ]

class Net(nn.Cell):
    def __init__(self, input):
        super(Net, self).__init__()
        self.x = Parameter(initializer(Tensor(input), input.shape), name='x1')
        self.op = "sum"
        self.all_reduce = P.AllReduce(self.op, group=HCCL_WORLD_COMM_GROUP)

    def construct(self):
        return self.all_reduce(self.x)


def test_AllReduce():
    # all_reduce = Net(x1)
    # output1 = all_reduce()
    # output1.asnumpy()

    # for key, value in enumerate(inputs):
    #     x = np.ones([value // 4]).astype(np.float32) * 0.01 * (rank + 1)
    #     all_reduce = Net(x)
    #     total = 0
    #     for _ in range(1000):
    #         start_tick = time.time()
    #         output2 = all_reduce()
    #         # output2.asnumpy()
    #         end_tick = time.time()
    #         total += (end_tick - start_tick) * 1000
    #     print("Time cost for AllReduce:", value, total / 1000)

    # profiler = ms.Profiler(start_profile=False, output_path=coll+"_"+str(args.buff_size))
    # profiler.start()
    x = np.ones([buff_size // 4]).astype(np.float32) * 0.01 * (rank + 1)
    all_reduce = Net(x)
    # total = 0
    # for _ in range(1000):
    output2 = all_reduce()
    # profiler.stop()
    # profiler.analyse()

test_AllReduce()
