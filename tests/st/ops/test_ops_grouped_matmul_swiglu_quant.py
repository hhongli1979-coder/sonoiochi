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
import os
import numpy as np
import pytest
import mindspore as ms
from mindspore import ops
from mindspore.ops.auto_generate import GroupedMatmulV4, SplitWithSize, DynamicQuantExt

from tests.mark_utils import arg_mark


class GroupedMatmulSwigluQuantNet(ms.nn.Cell):
    def __init__(self, weight):
        super().__init__()
        self.gmm = GroupedMatmulV4()
        self.split = SplitWithSize()
        self.dynamic_quant = DynamicQuantExt()
        self.weight = ms.Parameter(weight)

    @ms.jit(infer_boost="on", jit_level="O0")
    def construct(self, x, scale, pertoken_scale, group_list, dynamic_quant_scale):
        out = self.gmm([x], [self.weight], None, [scale], None, None, None, [pertoken_scale],
                       group_list, split_item=3, group_type=0, group_list_type=0)[0]
        out_shape = x.shape[:-1] + (self.weight.shape[-1],)
        out = ops.cast(out, scale.dtype)
        out = ops.reshape(out, out_shape)
        shp = out.shape[-1] // 2
        sizes = (shp, shp)
        gate, hidden = self.split(out, sizes, -1)
        gate = ms.nn.SiLU()(gate)
        res = ops.mul(hidden, gate)
        quant_out = self.dynamic_quant(res, dynamic_quant_scale)
        return quant_out


def gmm_swiglu_quant(x, weight, weight_scale, x_scale, m):
    c_temp1 = ops.matmul(x.astype(ms.float32), weight.astype(ms.float32))
    c_temp2 = ops.mul(c_temp1, weight_scale)
    c_temp3 = ops.mul(c_temp2, x_scale.reshape(m, 1))
    c_temp4 = ops.swiglu(c_temp3, dim=-1)
    maxv = ops.max(ops.abs(c_temp4), axis=-1)[0]
    quantScaleOutput = 127 / maxv
    quantOutput = ops.round(c_temp4 * quantScaleOutput.reshape(m, 1)).astype(ms.int8)
    quantScaleOutput = 1 / quantScaleOutput
    return quantOutput, quantScaleOutput


def get_gmm_swiglu_quant_golden(x, weight, weight_scale, x_scale, group_list):
    M, N = x.shape[0], weight.shape[2]
    quantOutput = ops.zeros((M, N // 2)).astype(ms.int8)
    quantScaleOutput = ops.zeros((M,)).astype(ms.float32)
    start_idx = 0
    prev = 0
    groupList = group_list.tolist()
    for i, value in enumerate(groupList):
        cur = value
        cnt = cur - prev
        prev = cur
        if cnt > 0:
            quantOutput[start_idx:start_idx + cnt], quantScaleOutput[start_idx:start_idx + cnt] = \
                gmm_swiglu_quant(x[start_idx:start_idx + cnt],
                                 weight[i],
                                 weight_scale[i],
                                 x_scale[start_idx:start_idx + cnt],
                                 cnt)
        start_idx += cnt
    return quantOutput, quantScaleOutput


def get_inputs(E, M, K, N):
    x = ms.Tensor(np.random.randint(-128, 127, size=(M, K), dtype=np.int8))
    weight = ms.Tensor(np.random.randint(-128, 127, size=(E, K, N), dtype=np.int8))
    weight_scale = ms.Tensor(np.random.randn(E, N), dtype=ms.bfloat16)
    pertoken_scale = ms.Tensor(np.random.randn(M), dtype=ms.float32)
    group_list = np.cumsum(np.random.randint(0, 128, size=(E,)), axis=0)
    if group_list[-1] > M:
        group_list = group_list * M / group_list[-1]
    group_list[-1] = M
    group_list = ms.Tensor(group_list, ms.int64)
    dynamic_quant_scale = ms.Tensor(np.ones((N // 2)), dtype=ms.bfloat16)
    return x, weight, weight_scale, pertoken_scale, group_list, dynamic_quant_scale


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('shape', [[16, 32, 7168, 2048], [8, 128, 7168, 1024]])
def test_grouped_matmul_swiglu_quant(shape):
    """
    Feature: Test grouped_matmul_swiglu_quant.
    Description: grouped_matmul_swiglu_quant test.
    Expectation: result is as expected.
    """
    os.environ['MS_INTERNAL_ENABLE_NZ_OPS'] = "GroupedMatmulSwigluQuant"
    np.random.seed(1)
    E, M, K, N = shape
    x, weight, weight_scale, pertoken_scale, group_list, dynamic_quant_scale = get_inputs(E, M, K, N)
    golden = get_gmm_swiglu_quant_golden(x, weight, weight_scale, pertoken_scale, group_list)

    net = GroupedMatmulSwigluQuantNet(weight)
    dyn_x = ms.Tensor(shape=[None, K], dtype=ms.int8)
    net.set_inputs(x=dyn_x)
    msout = net(x, weight_scale, pertoken_scale, group_list, dynamic_quant_scale)

    np.testing.assert_allclose(msout[1].asnumpy(), golden[1].asnumpy(), rtol=1e-3, atol=1e-3)
