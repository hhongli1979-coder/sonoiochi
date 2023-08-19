# Copyright 2019 Huawei Technologies Co., Ltd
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

import numpy as np

import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
from mindspore import context
from mindspore.common.api import _cell_graph_executor
from mindspore.context import set_auto_parallel_context
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from mindspore.common.initializer import initializer
from mindspore.common.parameter import Parameter
from tests.ut.python.ops.test_math_ops import VirtualLoss


def setup_function():
    context.set_auto_parallel_context(dataset_strategy="full_batch")


grad_all = C.GradOperation(get_all=True)


class NetWithLoss(nn.Cell):
    def __init__(self, network):
        super(NetWithLoss, self).__init__()
        self.loss = VirtualLoss()
        self.network = network

    def construct(self, x):
        predict = self.network(x)
        return self.loss(predict)


class GradWrap(nn.Cell):
    def __init__(self, network):
        super(GradWrap, self).__init__()
        self.network = network

    def construct(self, *inputs):
        return grad_all(self.network)(*inputs)


def compile_net(net, *inputs):
    net.set_train()
    _cell_graph_executor.compile(net, *inputs)


class Net(nn.Cell):
    def __init__(self, head_num, in_strategy=None):
        super(Net, self).__init__()
        self.reshape = P.Reshape()
        self.drop_gen_mask = P.DropoutGenMask()
        self.fa_op = P.FlashAttentionScore(head_num=head_num).shard(in_strategy=in_strategy)
        self.keep_prob = Tensor(0.1, ms.float16)

    def construct(self, query, key, value, attn_mask, drop_mask, real_shift, padding_mask):
        bsz, head_num, seq_len, _ = drop_mask.shape
        drop_mask_bits = self.reshape(self.drop_gen_mask((bsz, head_num, seq_len, seq_len),
                                                         self.keep_prob),
                                      (bsz, head_num, seq_len, -1))
        return self.fa_op(query, key, value, attn_mask, drop_mask_bits, real_shift, padding_mask)


def test_self_attention_standalone():
    context.reset_auto_parallel_context()
    set_auto_parallel_context(device_num=8, global_rank=0)
    context.set_auto_parallel_context(parallel_mode="stand_alone")
    B = 8
    S = 1024
    H = 2048
    N = 16
    D = H // N
    query = Tensor(np.ones((B, S, H), dtype=np.float16))
    key = Tensor(np.ones((B, S, H), dtype=np.float16))
    value = Tensor(np.ones((B, S, H), dtype=np.float16))
    real_shift = Tensor(np.ones((B, N, S, D), dtype=np.float16))
    drop_mask = Tensor(np.ones((B, N, S, S // 8), dtype=np.uint8))
    padding_mask = Tensor(np.ones((B, N, S, S), dtype=np.float16))
    attn_mask = Tensor(np.ones((B, 1, S, S), dtype=np.float16))
    net = Net(N)
    compile_net(net, query, key, value, attn_mask, drop_mask, real_shift, padding_mask)


def test_flash_attention_semi_auto_parallel():
    set_auto_parallel_context(device_num=8, global_rank=0)
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel")
    B = 8
    S = 1024
    H = 2048
    N = 16
    D = H // N
    dp = 2
    mp = 4
    query = Tensor(np.ones((B, S, H), dtype=np.float16))
    key = Tensor(np.ones((B, S, H), dtype=np.float16))
    value = Tensor(np.ones((B, S, H), dtype=np.float16))
    real_shift = Tensor(np.ones((B, N, S, D), dtype=np.float16))
    drop_mask = Tensor(np.ones((B, N, S, S // 8), dtype=np.uint8))
    padding_mask = Tensor(np.ones((B, N, S, S), dtype=np.float16))
    attn_mask = Tensor(np.ones((B, 1, S, S), dtype=np.float16))
    net = Net(N, ((dp, 1, mp), (dp, 1, mp), (dp, 1, mp), (dp, 1, 1, 1), (dp, mp, 1, 1), (dp, mp, 1, 1), (dp, mp, 1, 1)))
    compile_net(net, query, key, value, attn_mask, drop_mask, real_shift, padding_mask)


def test_flash_attention_semi_auto_parallel_with_optional_input():
    set_auto_parallel_context(device_num=8, global_rank=0)
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel")
    B = 8
    S = 1024
    H = 2048
    N = 16
    D = H // N
    dp = 2
    mp = 4
    query = Tensor(np.ones((B, S, H), dtype=np.float16))
    key = Tensor(np.ones((B, S, H), dtype=np.float16))
    value = Tensor(np.ones((B, S, H), dtype=np.float16))
    real_shift = Tensor(0.0, dtype=ms.float16)
    drop_mask = Tensor(1.0, dtype=ms.uint8)
    padding_mask = Tensor(0.0, dtype=ms.float16)
    attn_mask = Tensor(np.ones((B, 1, S, S), dtype=np.float16))
    net = Net(N, ((dp, 1, mp), (dp, 1, mp), (dp, 1, mp), (1, 1, 1, 1), (), (), ()))
    compile_net(net, query, key, value, attn_mask, drop_mask, real_shift, padding_mask)


def test_flash_attention_dp():
    set_auto_parallel_context(device_num=8, global_rank=0)
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel")
    B = 8
    S = 1024
    H = 2048
    N = 16
    D = H // N
    query = Tensor(np.ones((B, S, H), dtype=np.float16))
    key = Tensor(np.ones((B, S, H), dtype=np.float16))
    value = Tensor(np.ones((B, S, H), dtype=np.float16))
    real_shift = Tensor(np.ones((B, N, S, D), dtype=np.float16))
    drop_mask = Tensor(np.ones((B, N, S, S // 8), dtype=np.uint8))
    padding_mask = Tensor(np.ones((B, N, S, S), dtype=np.float16))
    attn_mask = Tensor(np.ones((B, 1, S, S), dtype=np.float16))
    net = Net(N)
    compile_net(net, query, key, value, attn_mask, drop_mask, real_shift, padding_mask)


def test_flash_attention_auto_parallel():
    set_auto_parallel_context(device_num=8, global_rank=0)
    context.set_auto_parallel_context(parallel_mode="auto_parallel")
    B = 8
    S = 1024
    H = 2048
    N = 16
    D = H // N
    query = Tensor(np.ones((B, S, H), dtype=np.float16))
    key = Tensor(np.ones((B, S, H), dtype=np.float16))
    value = Tensor(np.ones((B, S, H), dtype=np.float16))
    real_shift = Tensor(np.ones((B, N, S, D), dtype=np.float16))
    drop_mask = Tensor(np.ones((B, N, S, S // 8), dtype=np.uint8))
    padding_mask = Tensor(np.ones((B, N, S, S), dtype=np.float16))
    attn_mask = Tensor(np.ones((B, 1, S, S), dtype=np.float16))
    net = Net(N)
    compile_net(net, query, key, value, attn_mask, drop_mask, real_shift, padding_mask)


def test_flash_attention_auto_parallel_with_optional_input():
    set_auto_parallel_context(device_num=8, global_rank=0)
    context.set_auto_parallel_context(parallel_mode="auto_parallel")
    B = 8
    S = 1024
    H = 2048
    N = 16
    D = H // N
    query = Tensor(np.ones((B, S, H), dtype=np.float16))
    key = Tensor(np.ones((B, S, H), dtype=np.float16))
    value = Tensor(np.ones((B, S, H), dtype=np.float16))
    real_shift = Tensor(0.0, dtype=ms.float16)
    drop_mask = Tensor(1.0, dtype=ms.uint8)
    padding_mask = Tensor(0.0, dtype=ms.float16)
    attn_mask = Tensor(np.ones((B, 1, S, S), dtype=np.float16))
    net = Net(N)
    compile_net(net, query, key, value, attn_mask, drop_mask, real_shift, padding_mask)

