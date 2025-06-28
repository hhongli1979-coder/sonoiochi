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
import numpy as np
import pytest
import mindspore as ms
from mindspore import context, Tensor
from mindspore.nn import Cell
from mindspore.ops.auto_generate import grouped_matmul_a8w4

from tests.mark_utils import arg_mark


class GroupedMatmulA8W4Net(Cell):
    def __init__(self):
        super().__init__()
        self.gmm_v4 = grouped_matmul_a8w4

    def construct(self, x, weight, bias=None, scale=None, offset=None, antiquant_scale=None,
                  antiquant_offset=None, pertoken_scale=None, group_list=None, split_item=3,
                  group_type=-1, group_list_type=0, output_type=None):
        out = self.gmm_v4(x, weight, bias, scale, offset, antiquant_scale, antiquant_offset,
                          pertoken_scale, group_list, split_item=split_item, group_type=group_type,
                          group_list_type=group_list_type, output_type=output_type)
        return out


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['KBK', 'pynative'])
@pytest.mark.parametrize('output_type', [ms.float16, ms.bfloat16])
def test_ops_grouped_mamtul_a8w4(mode, output_type):
    """
    Feature: pyboost function.
    Description: test GroupedMatmulA8W4 op.
    Expectation: success.
    """
    np.random.seed(1)
    context.set_context(device_target="Ascend")
    if mode == 'KBK':
        ms.set_context(mode=ms.GRAPH_MODE)
        ms.set_context(jit_level='O0')
    elif mode == 'pynative':
        ms.set_context(mode=ms.PYNATIVE_MODE)
    gmm_a8w4_net = GroupedMatmulA8W4Net()

    E = 8
    M = 32
    K = 256
    N = 128
    split_item = 3
    group_type = 0
    group_list_type = 1

    x_np = np.random.randint(-5, 5, size=(M, K)).astype(np.int8)
    w_np = np.random.randint(-5, 5, size=(E, K, N)).astype(np.int8)
    w_int4_np = w_np.reshape(-1) & 0x000F
    w_int4_np = w_int4_np[0::2] | (w_int4_np[1::2] << 4)
    w_int4_np = w_int4_np.reshape(E, K, N // 2)
    scale_np = np.random.normal(0, 0.01, size=(E, 1, N)).astype(np.float32)
    scale_np_uint64 = np.frombuffer(scale_np.tobytes(), dtype=np.uint32).astype(np.uint64).reshape(E, 1, N)
    bias_np = 8 * (w_np.astype(np.float32) * scale_np).sum(axis=1)
    pertoken_scale_np = np.random.normal(0, 0.01, (M, 1)).astype(np.float32)
    group_list_np = np.array([1, 2, 7, 4, 4, 4, 2, 8], dtype=np.int64)

    index = np.cumsum(group_list_np)
    x_np_split = np.split(x_np, index, axis=0)
    pertoken_scale_np_split = np.split(pertoken_scale_np, index, axis=0)
    out_list = []
    scale_fp32 = scale_np_uint64.astype(np.uint32)
    scale_fp32.dtype = np.float32
    for i in range(E):
        mm = np.matmul(x_np_split[i].astype(np.int32), w_np[i].astype(np.int32)).astype(np.float32)
        mm = mm * scale_fp32[i] * pertoken_scale_np_split[i]
        out_list.append(mm)
    expect = np.concatenate(out_list, axis=0)

    x = [Tensor(x_np, ms.int8)]
    weight = [Tensor(w_int4_np, dtype=ms.qint4x2)]
    bias = [Tensor(bias_np, ms.float32)]
    scale = [Tensor(scale_np_uint64, ms.uint64)]
    pertoken_scale = [Tensor(pertoken_scale_np, ms.float32)]
    group_list = Tensor(group_list_np, ms.int64)
    out = gmm_a8w4_net(x, weight, bias=bias, scale=scale, pertoken_scale=pertoken_scale,
                     group_list=group_list, split_item=split_item, group_type=group_type,
                     group_list_type=group_list_type, output_type=output_type)[0]
    cnt = expect.shape[0]
    np.testing.assert_allclose(expect.astype(np.float32), out[:cnt].astype(ms.float32).asnumpy(), rtol=5e-3, atol=5e-3)
