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
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor
from mindspore.common import dtype as mstype
from mindspore.nn import Cell
from mindspore.ops.operations._inner_ops import FFN


class MoeFFNA16W4Cell(Cell):
    """
    MoeFFNA16W4Cell
    """

    def __init__(self):
        super().__init__()
        self.ffn = FFN('fastgelu', 1)

    def construct(self, x, w1, w2, expert_tokens, bias1, bias2, anti_scale1, anti_scale2, anti_offset1, anti_offset2):
        x = self.ffn(x, w1, w2, expert_tokens, bias1, bias2,
                     None, None, None, None, anti_scale1, anti_scale2, anti_offset1, anti_offset2)
        return x


class MoeFFNA16W16Cell(Cell):
    """
    MoeFFNA16W16Cell
    """

    def __init__(self):
        super().__init__()
        self.ffn = FFN('fastgelu', 1)

    def construct(self, x, w1, w2, expert_tokens, bias1, bias2):
        x = self.ffn(x, w1, w2, expert_tokens, bias1, bias2)
        return x


def np_antiquant(np_data, scale, offset):
    """mindspore implemented antiquant"""
    np_antiquant_data = np_data.astype(np.float16)
    if offset is None:
        offset = 0
    np_antiquant_data = scale * (np_antiquant_data + offset)
    np_antiquant_data = np_antiquant_data.astype(np.float16)
    return np_antiquant_data


def np_int4data_pack_to_int8(np_data):
    """pack int4(represented in int8) data to int8(int4*2)"""
    np_data = np_data.astype(np.int8)
    np_data &= 0x000F
    np_data[..., 0::2] <<= 0
    np_data[..., 1::2] <<= 4
    np_int4_data = np_data[..., 0::2] | np_data[..., 1::2]
    return np_int4_data


def np_gen_int4_data_pergroup(expert_num, group_num, channel_in, channel_out):
    int8_data = np.random.randint(-8, 7, size=(expert_num, channel_in, channel_out)).astype(np.int8)
    int4_data = np_int4data_pack_to_int8(int8_data)
    antiquant_scale = np.random.rand(expert_num, 1, channel_out).astype(np.float16)
    antiquant_offset = np.random.rand(expert_num, 1, channel_out).astype(np.float16)
    fp16_data = np_antiquant(int8_data, antiquant_scale, antiquant_offset)
    antiquant_scale.repeat(group_num, 1)
    antiquant_offset.repeat(group_num, 1)
    int4_data = Tensor(int4_data, dtype=mstype.qint4x2)
    return fp16_data, int4_data, antiquant_scale, antiquant_offset


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
def test_ms_moe():
    """
    feature: test int4 dtype parameter
    Description: test antiquant using moe quant cell
    Expectation: accuracy in tolerance
    """
    ms.set_context(device_target='Ascend', mode=ms.GRAPH_MODE)
    batch_seq = 3
    hid_size = 10
    ffn_hid_size = 12
    expert_num = 4
    group_num = 2
    x = np.random.rand(batch_seq, hid_size).astype(np.float16)
    expert_tokens = np.array([1, 1, 1, 0]).astype(np.int64)
    bias1 = np.random.rand(expert_num, ffn_hid_size).astype(np.float16)
    bias2 = np.random.rand(expert_num, hid_size).astype(np.float16)

    w1_fp16, w1_int4, w1_antiquant_scale, w1_antiquant_offset = np_gen_int4_data_pergroup(expert_num, group_num,
                                                                                          hid_size, ffn_hid_size)
    w2_fp16, w2_int4, w2_antiquant_scale, w2_antiquant_offset = np_gen_int4_data_pergroup(expert_num, group_num,
                                                                                          ffn_hid_size, hid_size)

    moe_w4_input = [x, w1_int4, w2_int4, expert_tokens, bias1, bias2, w1_antiquant_scale, w2_antiquant_scale,
                    w1_antiquant_offset, w2_antiquant_offset]
    moe_fp16_input = [x, w1_fp16, w2_fp16, expert_tokens, bias1, bias2]
    ms_moe_fp16 = MoeFFNA16W16Cell()
    ms_moe_fp16_out = ms_moe_fp16(*[Tensor(x) for x in moe_fp16_input]).asnumpy()
    ms_moe_a16w4 = MoeFFNA16W4Cell()
    ms_moe_a16w4_out = ms_moe_a16w4(*[Tensor(x) for x in moe_w4_input]).asnumpy()
    np.testing.assert_allclose(ms_moe_fp16_out, ms_moe_a16w4_out, rtol=1e-4)
