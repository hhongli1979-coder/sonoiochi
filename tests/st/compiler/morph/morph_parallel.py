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
import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore.ops import operations as P
from mindspore import Tensor, Parameter
from mindspore.communication import get_rank, init, get_group_size

def infer_dtype(*args):
    return args[0]

def infer_shape(*args):
    return args[0]

def all2allv(x, rank_id):
    if rank_id == 0:
        send_list, recv_list = [1, 3], [1, 2]
    else:
        send_list, recv_list = [2, 2], [3, 2]

    if rank_id == 0:
        print("before entrance a2av", x)
    x = ops.AlltoAllV(send_list, recv_list)(x)
    if rank_id == 0:
        print("after entrance a2av", x)

    if rank_id == 0:
        print("before exit a2av", x)
    x = ops.AlltoAllV(recv_list, send_list)(x)
    if rank_id == 0:
        print("after exit a2av", x)
    return x

class MorpTestNet(nn.Cell):
    def __init__(self):
        super(MorpTestNet, self).__init__()
        self.rank_id = get_rank()
        self.dp = get_group_size()
        self.add = P.Add().shard(((self.dp,), (self.dp,)))
        self.hook = P.Morph(all2allv, infer_shape, infer_dtype)

    def construct(self, x1, x2):
        if self.rank_id == 0:
            print ("x1 = ", x1)
            print ("x2 = ", x2)
        o1 = self.add(x1, x2)
        if self.rank_id == 0:
            print ("o1 = ", o1)
        o2 = self.hook(o1, self.rank_id)
        if self.rank_id == 0:
            print ("o2 = ", o2)
        o3 = self.add(o2, x2)
        if self.rank_id == 0:
            print ("o3 = ", o3)
        return o3

def init_env():
    init()
    context.set_context(mode=ms.GRAPH_MODE, device_target='Ascend', jit_level="O1")
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel")

def test_semi_auto_parallel():
    init_env()

    rank_id = get_rank()
    x1 = ms.Tensor(np.arange(1, 9), dtype=ms.float32)
    x2 = ms.Tensor(np.arange(1, 9) * 0.1, dtype=ms.float32)

    net = MorpTestNet()
    net.shard(((get_group_size(),), ))
    out = net(x1, x2)
    if rank_id == 0:
        print ("out: ", out)
