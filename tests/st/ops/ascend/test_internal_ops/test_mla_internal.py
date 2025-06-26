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

import os
import csv
import numpy as np
import math
import pytest
import sys
import mindspore as ms
from enum import Enum
from mindspore import context, Profiler, ops
from mindspore.nn import Cell

np.set_printoptions(precision=2, suppress=True, linewidth=200, threshold=1200)
os.environ["MS_INTERNAL_ENABLE_MLA_ROUTER"] = "internal"

I8MIN = -128
I8MAX = 127
I8DIFF = I8MAX - I8MIN
BLOCK_SIZE_SET = (16, 32, 64, 128)
LAYOUT_SET = ("BSH", "BNSD", "TH")
INPUT_TYPE_SET = ("float16", "float32")

def set_default(i_test: dict):
    i_test["d_rope"] = i_test.get("d_rope", 0)
    i_test["is_mla"] = i_test.get("is_mla", 0)
    i_test["is_alibi"] = i_test.get("is_alibi", 0)
    i_test["is_amask"] = i_test.get("is_amask", 0)
    i_test["is_low_tri"] = i_test.get("is_low_tri", 0)
    return i_test

def data2uint8(data: np.ndarray):
    # left is low and right is high
    tmp = data.astype(bool).astype(np.uint8).flatten()
    assert tmp.shape[0] % 8 == 0
    tmp = np.reshape(tmp, newshape=(-1, 8))  # b, 8
    for i in range(8):
        tmp[:, i] = tmp[:, i] * 2 ** i
    res = np.sum(tmp, axis=-1).astype(np.uint8)
    return res


def uint82data(data: np.ndarray):
    # left is low and right is high
    assert data.dtype == np.uint8
    tmp = data.flatten()
    res = np.zeros(shape=(tmp.shape[0], 8)).astype(np.uint8)
    for i in range(8):
        res[:, i] = tmp & 1
        tmp = tmp >> 1
    res = res.flatten()
    return res


def rerandom(data: np.ndarray):
    val_max = np.max(np.abs(data))
    rand = np.random.uniform(low=val_max * -0.1, high=val_max * 0.1, size=data.shape)
    rand = rand.astype(data.dtype)
    res = data + rand
    return res


def quant(data: np.ndarray, dtype, quant_mode: int, rerand=True):
    '''
    quant_mode 不量化=0 per-channel=1 per-token=2
    '''
    assert quant_mode in (1, 2)
    assert data.ndim == 5  # B S N 1 D
    if data.dtype in (np.uint8, np.int8):
        data = data.astype(np.float32)
    if quant_mode == 1:
        reduce_axes = (0, 1)
    else:
        reduce_axes = (2, 3, 4)
    val_min = np.min(data, axis=reduce_axes, keepdims=True)
    val_max = np.max(data, axis=reduce_axes, keepdims=True)
    val_diff = val_max - val_min
    val_diff = np.where(val_diff == 0, I8DIFF, val_diff)
    quant_scale = I8DIFF / val_diff
    antiquant_scale = val_diff / I8DIFF
    quant_offset = (val_max * I8MIN - val_min * I8MAX) / val_diff
    antiquant_offset = -quant_offset
    quant_int8 = data * quant_scale + quant_offset
    legal_min = np.min(quant_int8)
    legal_max = np.max(quant_int8)
    if legal_min < I8MIN - 1:
        raise Exception("[Error] min of quant_int8 is %f" % legal_min)
    if legal_max > I8MAX + 1:
        raise Exception("[Error] max of quant_int8 is %f" % legal_max)
    if rerand:
        antiquant_scale = rerandom(antiquant_scale)
        antiquant_offset = rerandom(antiquant_offset)
    quant_int8 = quant_int8.astype(np.int8)
    antiquant_scale = antiquant_scale.astype(dtype)
    antiquant_offset = antiquant_offset.astype(dtype)
    return quant_int8, antiquant_scale, antiquant_offset


def antiquant(quant_int8, antiquant_scale, antiquant_offset, dtype):
    res = (quant_int8.astype(dtype) + antiquant_offset) * antiquant_scale
    return res


def concat_zeros(data: np.ndarray, axis: int, size: int):
    add_shape = list(data.shape)
    add_shape[axis] = size
    zeros = np.zeros(shape=add_shape, dtype=data.dtype)
    res = np.concatenate([data, zeros], axis=axis)
    return res


def sq2multi(data: np.ndarray, axis: int, sq: np.ndarray):
    b = sq.shape[0]
    assert sq.ndim == 1  # (b,)
    assert data.shape[axis] == np.sum(sq)
    res = list()
    cnt = 0
    for i in range(b):
        string = [":"] * data.ndim
        string[axis] = "%d: %d" % (cnt, cnt + sq[i])
        cnt += sq[i]
        string = "data[" + ", ".join(string) + "]"
        res.append(eval(string))
    return res


def skv2multi(data: np.ndarray, axis: int, skv: np.ndarray):
    b = skv.shape[0]
    assert skv.ndim == 1  # (b,)
    assert data.shape[0] == b  # same batch
    res = list()
    for i in range(b):
        string = [":"] * data.ndim
        string[0] = "i"
        string[axis] = ":%d" % skv[i]
        string = "data[" + ", ".join(string) + "]"
        res.append(eval(string))
    return res


class MLABase:
    def check_dynamic_shape(self, ipt: dict):
        for k in ipt:
            if isinstance(ipt[k], dict):
                self.i_test_dict = ipt
            else:
                self.i_test_dict = {"testcase": ipt}
            break
        self.names = list(self.i_test_dict.keys())
        for i in range(1, len(self.names)):
            for k in self.i_test_dict[self.names[i]]:
                if k in ("b", "sq", "skv", "max_skv", "msprof"):
                    continue
                if self.i_test_dict[self.names[i]][k] != self.i_test_dict[self.names[0]][k]:
                    raise Exception("[Error] %s of %s and %s is not equal in dynamic shape" %
                        (k, self.names[i], self.names[0]))

    def npu_init(self, net_function):
        first_case = self.i_test_dict[self.names[0]]
        i_init = {
            "q_head_num": first_case["nq"],  # dtype: int
            "tor": 1 / math.sqrt(first_case["d"] + first_case["d_rope"]),  # dtype: float
            "kv_head_num": first_case["nkv"],  # dtype: int
            "mask_type": "MASK_NONE" if first_case["is_low_tri"] == 0 else "MASK_SPEC",
        }
        context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=True, save_graphs_path="pa_graph")
        context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})
        self.net = net_function(**i_init)

    def save_bin(self):
        if self.mode == "gen":
            self.gen["query"].tofile("i0-query.bin")
            self.gen["key_cache"].tofile("i1-key_cache.bin")
            if not self.i_test["is_mla"]:
                self.gen["value_cache"].tofile("i2-value_cache.bin")
            if self.i_test["d_rope"]:
                self.gen["query_rope"].tofile("i3-query_rope.bin")
                self.gen["key_cache_rope"].tofile("i4-key_cache_rope.bin")
            self.gen["block_tables"].tofile("i5-block_tables.bin")
            self.gen["q_seq_len"].tofile("i6-q_seq_len.bin")
            self.gen["kv_seq_len"].tofile("i7-kv_seq_len.bin")
            if self.i_test["quant_mode"]:
                self.gen["antiquant_scale"].tofile("i8-antiquant_scale.bin")
                self.gen["antiquant_offset"].tofile("i9-antiquant_offset.bin")
            if self.i_test["is_alibi"]:
                self.gen["alibi_mask"].tofile("i10-alibi_mask.bin")
            if self.i_test["is_amask"]:
                self.gen["attn_mask"].tofile("i11-attn_mask.bin")
            if self.i_test["drop_prop"] > 0.0:
                self.gen["drop_mask"].tofile("dmask.bin")

        self.gen["s"].tofile("s.bin")
        self.gen["score_max"].tofile("score_max.bin")
        self.gen["score_sum"].tofile("score_sum.bin")
        self.gen["p"].tofile("p.bin")
        self.gen["attention_out"].tofile("o0-attention_out.bin")

    def load_bin(self):
        self.load["query"] = np.fromfile("i0-query.bin", dtype=self.i_test["type"])
        if self.i_test["d_rope"]:
            self.load["query_rope"] = np.fromfile("i3-query_rope.bin", dtype=self.i_test["type"])
        if self.i_test["quant_mode"]:
            self.load["key_cache"] = np.fromfile("i1-key_cache.bin", dtype=np.int8)
            if self.i_test["d_rope"]:
                self.load["key_cache_rope"] = np.fromfile("i4-key_cache_rope.bin", dtype=np.int8)
            if not self.i_test["is_mla"]:
                self.load["value_cache"] = np.fromfile("i2-value_cache.bin", dtype=np.int8)
            self.load["antiquant_scale"] = np.fromfile("i8-antiquant_scale.bin", dtype=np.float16)
            self.load["antiquant_offset"] = np.fromfile("i9-antiquant_offset.bin", dtype=np.float16)
        else:
            self.load["key_cache"] = np.fromfile("i1-key_cache.bin", dtype=self.i_test["type"])
            if self.i_test["d_rope"]:
                self.load["key_cache_rope"] = np.fromfile("i4-key_cache_rope.bin", dtype=self.i_test["type"])
            if not self.i_test["is_mla"]:
                self.load["value_cache"] = np.fromfile("i2-value_cache.bin", dtype=self.i_test["type"])
        self.load["block_tables"] = np.fromfile("i5-block_tables.bin", dtype=np.int32)
        self.load["q_seq_len"] = np.fromfile("i6-q_seq_len.bin", dtype=np.int32)
        self.load["kv_seq_len"] = np.fromfile("i7-kv_seq_len.bin", dtype=np.int32)
        if self.i_test["is_alibi"]:
            self.load["alibi_mask"] = np.fromfile("i10-alibi_mask.bin", dtype=self.i_test["type"])
        if self.i_test["is_amask"]:
            self.load["attn_mask"] = np.fromfile("i11-attn_mask.bin", dtype=np.float16)
        if self.i_test["drop_prop"] > 0.0:
            self.load["dmask_uint8"] = np.fromfile("dmask.bin", dtype=np.uint8)

    def calc_expect_func(self):
        # get parameters
        layout = self.i_test["layout"]
        if layout not in LAYOUT_SET:
            raise Exception("[Error] layout can only be %s, but got %s" % (
                LAYOUT_SET, layout))
        b = self.i_test["b"]
        multi_sq = False
        sq = self.i_test["sq"]
        if isinstance(sq, int):
            if layout == "TH":
                multi_sq = True
                sq = np.ones((b,)).astype(np.int32) * sq
        elif isinstance(sq, list):
            multi_sq = True
            sq = np.array(sq, dtype=np.int32)
            if sq.shape != (b,):
                raise Exception("[Error] sq.shape can only be "
                    "(b,) but got %s" % sq.shape)
        else:
            raise Exception("[Error] sq can only be "
                "int/list[int] but got %s" % sq)
        max_skv = self.i_test["max_skv"]
        multi_skv = False
        skv = self.i_test["skv"]
        if skv == "max":
            skv = max_skv
        elif isinstance(skv, int):
            pass
        elif isinstance(skv, list):
            multi_skv = True
            skv = np.array(skv, dtype=np.int32)
            if skv.shape != (b,):
                raise Exception("[Error] skv.shape can only be "
                    "(b,) but got %s" % skv.shape)
        elif skv == "rand-1":
            skv = int(np.random.randint(1, max_skv, 1)[0])
        elif skv == "rand-b":
            multi_skv = True
            skv = np.random.randint(1, max_skv, b).astype(np.int32)
        else:
            raise Exception("[Error] skv can only be "
                "max/int/list[int]/rand-1/rand-b but got %s" % skv)
        quant_mode = self.i_test["quant_mode"]
        if quant_mode not in (0, 1, 2):
            raise Exception("[Error] quant mode can only be quant-off=0 "
                "per-channel=1 per-token=2 but got %s" % quant_mode)
        gen_id = multi_sq * 2 + multi_skv
        '''
        gen_id multi_sq multi_skv Gen_speed Shape      Detail
        0      False    False     Fast      b, sq
        1      False    True      Slow      b, sq
        2      True     False     Slow      np.sum(sq) multi_skv go to gen_id=3
        3      True     True      Slow      np.sum(sq)
        '''
        if gen_id == 2:  # go to 3
            skv = np.array([skv] * b, dtype=np.int32)
        diff_skv = max_skv - skv  # int or tensor
        nq = self.i_test["nq"]
        n = self.i_test["nkv"]
        g = nq // n
        d = self.i_test["d"]
        d_rope = self.i_test["d_rope"]
        bs = b * max_skv
        block_size = self.i_test["blk_sz"]
        if block_size not in BLOCK_SIZE_SET:
            raise Exception("[Error] block size can only be %s, but got %d" % (
                BLOCK_SIZE_SET, block_size))
        if bs % block_size:
            raise Exception("[Error] bs mod block_size can only be 0, "
                "but got %d mod %d = %d" % (bs, block_size, bs % block_size))
        if d == 256 and block_size == 128:
            raise Exception("[Error] d == 256 and block_size == 128 are not legal, "
                "try block_size = 64")
        drop_prop = self.i_test["drop_prop"]
        assert 0.0 <= drop_prop <= 1.0
        if drop_prop > 0.0:
            is_dropout = True
        else:
            is_dropout = False
        input_type = self.i_test["type"]
        if input_type not in INPUT_TYPE_SET:
            raise Exception("[Error] input_type can only be %s, but got %s" % (
                INPUT_TYPE_SET, input_type))
        is_mla = self.i_test["is_mla"]

        np.random.seed(0)
        amask = None
        dmask = None
        alibi = None
        if layout == "BSH":
            if gen_id in (0, 1):
                sz_q = [b, sq, n, g, d + d_rope]
                sz_q_base = [b, sq, n, g, d]
                if d_rope:
                    sz_q_rope = [b, sq, n, g, d_rope]
            else:
                raise Exception("gen_id can only be in (0, 1) when layout=BSH, but got %d" % gen_id)
        elif layout == "BNSD":
            if gen_id in (0, 1):
                sz_q = [b, n, g, sq, d + d_rope]
                sz_q_base = [b, n, g, sq, d]
                if d_rope:
                    sz_q_rope = [b, n, g, sq, d_rope]
            else:
                raise Exception("gen_id can only be in (0, 1) when layout=BNSD, but got %d" % gen_id)
        else:  # TH
            if gen_id in (2, 3):
                sz_q = [np.sum(sq), n, g, d + d_rope]
                sz_q_base = [np.sum(sq), n, g, d]
                if d_rope:
                    sz_q_rope = [np.sum(sq), n, g, d_rope]
            else:
                raise Exception("gen_id can only be in (2, 3) when layout=TH, but got %d" % gen_id)
        if self.mode == "gen":
            q = np.random.uniform(-1.0, 1.0, size=sz_q)
            # BSH of k and v in pa
            k = np.random.uniform(-1.0, 1.0, size=[b, max_skv, n, 1, d + d_rope])
            if (is_mla):
                v = k[:, :, :, :, :d]
            else:
                v = np.random.uniform(-1.0, 1.0, size=[b, max_skv, n, 1, d])
            if (self.i_test.get("debug", 0)):
                q = np.ones(shape=sz_q)
                k = np.ones(shape=[b, max_skv, n, 1, d + d_rope])
                if (is_mla):
                    v = k[:, :, :, :, :d]
                else:
                    v = np.ones(shape=[b, max_skv, n, 1, d])
            q = q.astype(np.float16).astype(input_type)
            k = k.astype(np.float16).astype(input_type)
            v = v.astype(np.float16).astype(input_type)
            if quant_mode:
                k, k_anti_scale, k_anti_offset = quant(k, np.float16, quant_mode)
                if is_mla:
                    antiquant_scale = k_anti_scale
                    antiquant_offset = k_anti_offset
                else:
                    v, v_anti_scale, v_anti_offset = quant(v, np.float16, quant_mode)
                    antiquant_scale = np.stack([k_anti_scale, v_anti_scale], axis=0)
                    antiquant_offset = np.stack([k_anti_offset, v_anti_offset], axis=0)

                actual_antiquant_scale = antiquant_scale
                actual_antiquant_offset = antiquant_offset

            kv_seq_len = np.ones((b,)).astype(np.int32) * skv
            q_seq_len = np.ones(b).astype(np.int32) * sq
            # table
            max_num_blocks_per_query = max_skv // block_size
            table = np.arange(b * max_num_blocks_per_query).astype(np.int32)
            table = np.reshape(table, newshape=(b, max_num_blocks_per_query))
            # save data
            if layout == "TH":
                self.gen["query"] = q[:, :, :, :d].copy()
            else:
                self.gen["query"] = q[:, :, :, :, :d].copy()
            self.gen["key_cache"] = k[:, :, :, :, :d].copy()
            if not is_mla:
                self.gen["value_cache"] = v.copy()
            if d_rope:
                if layout == "TH":
                    self.gen["query_rope"] = q[:, :, :, d: d + d_rope].copy()
                else:
                    self.gen["query_rope"] = q[:, :, :, :, d: d + d_rope].copy()
                self.gen["key_cache_rope"] = k[:, :, :, :, d: d + d_rope].copy()
            self.gen["block_tables"] = table.copy()
            self.gen["q_seq_len"] = q_seq_len.copy()
            self.gen["kv_seq_len"] = kv_seq_len.copy()
            if quant_mode:
                self.gen["antiquant_scale"] = actual_antiquant_scale.copy()
                self.gen["antiquant_offset"] = actual_antiquant_offset.copy()
            if self.i_test["is_alibi"]:
                if gen_id in (0, 1):
                    sz_alibi = [b, n, g, sq, max_skv]
                elif gen_id in (2, 3):
                    sz_alibi = [n, g, np.sum(sq), max_skv]
                else:
                    raise Exception("gen_id can only in (0, 1, 2, 3), but got %d" % gen_id)
                alibi = np.random.uniform(-10.0, 0.0, size=sz_alibi)
                alibi = alibi.astype(np.float16).astype(input_type)
                self.gen["alibi_mask"] = alibi.copy()
            if self.i_test["is_amask"]:
                if gen_id in (0, 1):
                    sz_amask = [b, 1, 1, sq, max_skv]
                elif gen_id in (2, 3):
                    sz_amask = [1, 1, np.sum(sq), max_skv]
                else:
                    raise Exception("gen_id can only in (0, 1, 2, 3), but got %d" % gen_id)
                amask = np.random.randint(0, 2, size=sz_amask) * -10000
                amask = amask.astype(np.float16)
                self.gen["attn_mask"] = amask.copy()
            if is_dropout:  # 0 is drop, 1 is keep
                if gen_id in (0, 1):
                    sz_dmask = [b, 1, 1, sq, max_skv]
                elif gen_id in (2, 3):
                    sz_dmask = [1, 1, np.sum(sq), max_skv]
                else:
                    raise Exception("gen_id can only in (0, 1, 2, 3), but got %d" % gen_id)
                dmask = np.random.uniform(size=sz_dmask) > drop_prop
                dmask_uint8 = data2uint8(dmask)
                self.gen["drop_mask"] = dmask_uint8.copy()
        else:  # load
            q = self.load["query"].copy()
            q = np.reshape(q, newshape=sz_q_base)
            k = self.load["key_cache"].copy()
            k = np.reshape(k, newshape=[b, max_skv, n, 1, d])
            if is_mla:
                v = k
            else:
                v = self.load["value_cache"].copy()
                v = np.reshape(v, newshape=[b, max_skv, n, 1, d])
            if d_rope:
                q_rope = self.load["query_rope"].copy()
                q_rope = np.reshape(q, newshape=sz_q_rope)
                q = np.concatenate([q, q_rope], axis=-1)
                k_rope = self.load["key_cache_rope"].copy()
                k_rope = np.reshape(k, newshape=[b, max_skv, n, 1, d_rope])
                k = np.concatenate([k, k_rope], axis=-1)
            # not use
            # block_tables = self.load["block_tables"].copy()
            # q_seq_len = self.load["q_seq_len"].copy()
            # kv_seq_len = self.load["kv_seq_len"].copy()
            if self.i_test["is_alibi"]:
                alibi = self.load["alibi_mask"].copy()
                if gen_id in (0, 1):
                    sz_alibi = [b, n, g, sq, max_skv]
                elif gen_id in (2, 3):
                    sz_alibi = [n, g, np.sum(sq), max_skv]
                else:
                    raise Exception("gen_id can only in (0, 1, 2, 3), but got %d" % gen_id)
                alibi = np.reshape(alibi, newshape=sz_alibi)
            if self.i_test["is_amask"]:
                amask = self.load["attn_mask"].copy()
                if gen_id in (0, 1):
                    sz_amask = [b, 1, 1, sq, max_skv]
                elif gen_id in (2, 3):
                    sz_amask = [1, 1, np.sum(sq), max_skv]
                else:
                    raise Exception("gen_id can only in (0, 1, 2, 3), but got %d" % gen_id)
                amask = np.reshape(amask, newshape=sz_amask)
            if is_dropout:  # 0 is drop, 1 is keep
                dmask_uint8 = self.load["drop_mask"].copy()
                dmask = uint82data(dmask_uint8)
                if gen_id in (0, 1):
                    sz_dmask = [b, 1, 1, sq, max_skv]
                elif gen_id in (2, 3):
                    sz_dmask = [1, 1, np.sum(sq), max_skv]
                else:
                    raise Exception("gen_id can only in (0, 1, 2, 3), but got %d" % gen_id)
                dmask = np.reshape(dmask, newshape=sz_dmask)
            if quant_mode:
                antiquant_scale = self.load["antiquant_scale"].copy()
                antiquant_offset = self.load["antiquant_offset"].copy()

        if quant_mode:  # antiquant
            if is_mla:
                if quant_mode == 1:
                    anti_shape = [1, 1] + list(k.shape)[2:]
                else:
                    anti_shape = list(k.shape)[:2] + [1, 1, 1]
                k_anti_scale = np.reshape(antiquant_scale, anti_shape)
                k_anti_offset = np.reshape(antiquant_offset, anti_shape)
                k = antiquant(k, k_anti_scale, k_anti_offset, np.float16)
                v = k[:, :, :, :, :d]
            else:
                if quant_mode == 1:
                    anti_shape = [2, 1, 1] + list(k.shape)[2:]
                else:
                    anti_shape = [2] + list(k.shape)[:2] + [1, 1, 1]
                antiquant_scale = np.reshape(antiquant_scale, anti_shape)
                antiquant_offset = np.reshape(antiquant_offset, anti_shape)
                k_anti_scale = antiquant_scale[0]
                v_anti_scale = antiquant_scale[1]
                k_anti_offset = antiquant_offset[0]
                v_anti_offset = antiquant_offset[1]
                k = antiquant(k, k_anti_scale, k_anti_offset, np.float16)
                v = antiquant(v, v_anti_scale, v_anti_offset, np.float16)

        if gen_id == 0:
            if diff_skv:  # max_skv to skv
                # BSH of k and v in pa
                k = k[:, :skv, :, :, :]  # [b, skv, n, 1, d + d_rope]
                v = v[:, :skv, :, :, :]  # [b, skv, n, 1, d]
                if self.i_test["is_alibi"]:
                    alibi = alibi[:, :, :, :, :skv]  # [b, n, g, sq, skv]
                if self.i_test["is_amask"]:
                    amask = amask[:, :, :, :, :skv]  # [b, 1, 1, sq, skv]
                if is_dropout:  # 0 is drop, 1 is keep
                    dmask = dmask[:, :, :, :, :skv]  # [b, 1, 1, sq, skv]

            if layout == "BSH":
                q = np.transpose(q, axes=(0, 2, 3, 1, 4))  # [b, n, g, sq, d + d_rope]
            # BSH of k and v in pa
            k = np.transpose(k, axes=(0, 2, 3, 1, 4))  # [b, n, 1, skv, d + d_rope]
            v = np.transpose(v, axes=(0, 2, 3, 1, 4))  # [b, n, 1, skv, d]

            # np.matmul of float32 is faster 600 times than float16
            q = q.astype(np.float32)
            k = k.astype(np.float32)
            v = v.astype(np.float32)

            k_t = np.transpose(k, axes=(0, 1, 2, 4, 3))  # [b, n, 1, d + d_rope, skv]

            s0 = np.matmul(q, k_t)  # [b, n, g, sq, skv]

            tor = np.float32(math.sqrt(float(d + d_rope)))
            s1 = s0 / tor
            if self.i_test["is_alibi"]:
                s1 = s1 + alibi.astype(np.float32)
            if self.i_test["is_amask"]:
                s1 = s1 + amask.astype(np.float32)
            if self.i_test["is_low_tri"]:
                tri_mask = np.ones(shape=[b, 1, 1, sq, skv]).astype(np.float32)
                tri_mask = np.triu(tri_mask, skv - sq + 1)
                s1 = s1 - tri_mask.astype(np.float32) * np.float32(10000)

            score_max = np.max(s1, axis=-1, keepdims=True)  # [b, n, g, sq, 1]

            s2 = s1 - score_max  # [b, n, g, sq, skv]

            s3 = np.exp(s2)  # [b, n, g, sq, skv]
            if is_dropout:
                s3 = s3 * dmask.astype(np.float32) / (1 - np.float32(drop_prop))

            score_sum = np.sum(s3, axis=-1, keepdims=True)  # [b, n, g, sq, 1]

            p = s3 / score_sum  # [b, n, g, sq, skv]

            o = np.matmul(p, v)  # [b, n, g, sq, d]
            o = o.astype(input_type)

            if diff_skv:
                s0 = concat_zeros(s0, 4, diff_skv)  # [b, n, g, sq, max_skv]
                p = concat_zeros(p, 4, diff_skv)  # [b, n, g, sq, max_skv]

            if layout == "BSH":
                o = np.transpose(o, axes=(0, 3, 1, 2, 4))  # [b, sq, n, g, d]

        elif gen_id == 1:
            if layout == "BSH":
                q = np.transpose(q, axes=(0, 2, 3, 1, 4))  # [b, n, g, sq, d + d_rope]
            # BSH of k and v in pa
            k = np.transpose(k, axes=(0, 2, 3, 1, 4))  # [b, n, 1, max_skv, d + d_rope]
            v = np.transpose(v, axes=(0, 2, 3, 1, 4))  # [b, n, 1, max_skv, d]
            # tensor to list
            q = list(q)  # [b, n, g, sq, d + d_rope] to [n, g, sq, d + d_rope] * b
            k = skv2multi(k, 3, skv)  # [b, n, 1, max_skv, d + d_rope] to [n, 1, skv, d + d_rope] * b
            v = skv2multi(v, 3, skv)  # [b, n, 1, max_skv, d] to [n, 1, skv, d] * b
            if self.i_test["is_alibi"]:
                # [b, n, g, sq, max_skv] to [n, g, sq, max_skv] * b
                alibi = list(alibi)
                for i in range(b):
                    if diff_skv[i]:  # max_skv to skv
                        alibi[i] = alibi[i][:, :, :, :skv[i]]  # [n, g, sq, skv]
            if self.i_test["is_amask"]:
                # [b, 1, 1, sq, max_skv] to [1, 1, sq, max_skv] * b
                amask = list(amask)
                for i in range(b):
                    if diff_skv[i]:  # max_skv to skv
                        amask[i] = amask[i][:, :, :, :skv[i]]  # [1, 1, sq, skv]
            if is_dropout:  # 0 is drop, 1 is keep
                # [b, 1, 1, sq, max_skv] to [1, 1, sq, max_skv] * b
                dmask = list(dmask)
                for i in range(b):
                    if diff_skv[i]:  # max_skv to skv
                        dmask[i] = dmask[i][:, :, :, :skv[i]]  # [1, 1, sq, skv]

            s0 = [None] * b
            score_max = [None] * b
            score_sum = [None] * b
            p = [None] * b
            o = [None] * b
            for i in range(b):
                # np.matmul of float32 is faster 600 times than float16
                q[i] = q[i].astype(np.float32)
                k[i] = k[i].astype(np.float32)
                v[i] = v[i].astype(np.float32)

                k_t = np.transpose(k[i], axes=(0, 1, 3, 2))  # [n, 1, d + d_rope, skv]

                s0[i] = np.matmul(q[i], k_t)  # [n, g, sq, skv]

                tor = np.float32(math.sqrt(float(d + d_rope)))
                s1 = s0[i] / tor
                if self.i_test["is_alibi"]:
                    s1 = s1 + alibi[i].astype(np.float32)
                if self.i_test["is_amask"]:
                    s1 = s1 + amask[i].astype(np.float32)
                if self.i_test["is_low_tri"]:
                    tri_mask = np.ones(shape=[1, 1, sq, skv[i]]).astype(np.float32)
                    tri_mask = np.triu(tri_mask, skv[i] - sq + 1)
                    s1 = s1 - tri_mask.astype(np.float32) * np.float32(10000)

                score_max[i] = np.max(s1, axis=-1, keepdims=True)  # [n, g, sq, 1]

                s2 = s1 - score_max[i]  # [n, g, sq, skv]

                s3 = np.exp(s2)  # [n, g, sq, skv]
                if is_dropout:
                    s3 = s3 * dmask[i].astype(np.float32) / (1 - np.float32(drop_prop))

                score_sum[i] = np.sum(s3, axis=-1, keepdims=True)  # [n, g, sq, 1]

                p[i] = s3 / score_sum[i]  # [n, g, sq, skv]

                o[i] = np.matmul(p[i], v[i])  # [n, g, sq, d]
                o[i] = o[i].astype(input_type)

                if diff_skv[i]:
                    s0[i] = concat_zeros(s0[i], 3, diff_skv[i])  # [n, g, sq, max_skv]
                    p[i] = concat_zeros(p[i], 3, diff_skv[i])  # [n, g, sq, max_skv]

            s0 = np.stack(s0, axis=0)  # [b, n, g, sq, max_skv]
            score_max = np.stack(score_max, axis=0)  # [b, n, g, sq, 1]
            score_sum = np.stack(score_sum, axis=0)  # [b, n, g, sq, 1]
            p = np.stack(p, axis=0)  # [b, n, g, sq, max_skv]
            o = np.stack(o, axis=0)  # [b, n, g, sq, d]
            if layout == "BSH":
                o = np.transpose(o, axes=(0, 3, 1, 2, 4))  # [b, sq, n, g, d]

        elif gen_id in (2, 3):  # TH
            assert(layout == "TH")
            q = np.transpose(q, axes=(1, 2, 0, 3))  # [np.sum(sq), n, g, d + d_rope] to [n, g, np.sum(sq), d + d_rope]
            # BSH of k and v in pa
            k = np.transpose(k, axes=(0, 2, 3, 1, 4))  # [b, n, 1, max_skv, d + d_rope]
            v = np.transpose(v, axes=(0, 2, 3, 1, 4))  # [b, n, 1, max_skv, d]
            # tensor to list
            q = sq2multi(q, 2, sq)  # [n, g, np.sum(sq), d + d_rope] to [n, g, sq, d + d_rope] * b
            k = skv2multi(k, 3, skv)  # [b, n, 1, max_skv, d + d_rope] to [n, 1, skv, d + d_rope] * b
            v = skv2multi(v, 3, skv)  # [b, n, 1, max_skv, d] to [n, 1, skv, d] * b
            if self.i_test["is_alibi"]:
                # [n, g, np.sum(sq), max_skv] to [n, g, sq, max_skv] * b
                alibi = sq2multi(alibi, 2, sq)
                for i in range(b):
                    if diff_skv[i]:  # max_skv to skv
                        alibi[i] = alibi[i][:, :, :, :skv[i]]  # [n, g, sq, skv]
            if self.i_test["is_amask"]:
                # [1, 1, np.sum(sq), max_skv] to [1, 1, sq, max_skv] * b
                amask = sq2multi(amask, 2, sq)
                for i in range(b):
                    if diff_skv[i]:  # max_skv to skv
                        amask[i] = amask[i][:, :, :, :skv[i]]  # [1, 1, sq, skv]
            if is_dropout:  # 0 is drop, 1 is keep
                # [1, 1, np.sum(sq), max_skv] to [1, 1, sq, max_skv] * b
                dmask = sq2multi(dmask, 2, sq)
                for i in range(b):
                    if diff_skv[i]:  # max_skv to skv
                        dmask[i] = dmask[i][:, :, :, :skv[i]]  # [1, 1, sq, skv]

            s0 = [None] * b
            score_max = [None] * b
            score_sum = [None] * b
            p = [None] * b
            o = [None] * b
            for i in range(b):
                # np.matmul of float32 is faster 600 times than float16
                q[i] = q[i].astype(np.float32)
                k[i] = k[i].astype(np.float32)
                v[i] = v[i].astype(np.float32)

                k_t = np.transpose(k[i], axes=(0, 1, 3, 2))  # [n, 1, d + d_rope, skv]

                s0[i] = np.matmul(q[i], k_t)  # [n, g, sq, skv]

                tor = np.float32(math.sqrt(float(d + d_rope)))
                s1 = s0[i] / tor
                if self.i_test["is_alibi"]:
                    s1 = s1 + alibi[i].astype(np.float32)
                if self.i_test["is_amask"]:
                    s1 = s1 + amask[i].astype(np.float32)
                if self.i_test["is_low_tri"]:
                    tri_mask = np.ones(shape=[1, 1, sq[i], skv[i]]).astype(np.float32)
                    tri_mask = np.triu(tri_mask, skv[i] - sq[i] + 1)
                    s1 = s1 - tri_mask.astype(np.float32) * np.float32(10000)

                score_max[i] = np.max(s1, axis=-1, keepdims=True)  # [n, g, sq, 1]

                s2 = s1 - score_max[i]  # [n, g, sq, skv]

                s3 = np.exp(s2)  # [n, g, sq, skv]
                if is_dropout:
                    s3 = s3 * dmask[i].astype(np.float32) / (1 - np.float32(drop_prop))

                score_sum[i] = np.sum(s3, axis=-1, keepdims=True)  # [n, g, sq, 1]

                p[i] = s3 / score_sum[i]  # [n, g, sq, skv]

                o[i] = np.matmul(p[i], v[i])  # [n, g, sq, d]
                o[i] = o[i].astype(input_type)

                if diff_skv[i]:
                    s0[i] = concat_zeros(s0[i], 3, diff_skv[i])  # [n, g, sq, max_skv]
                    p[i] = concat_zeros(p[i], 3, diff_skv[i])  # [n, g, sq, max_skv]

            s0 = np.concatenate(s0, axis=2)  # [n, g, np.sum(sq), max_skv]
            score_max = np.concatenate(score_max, axis=2)  # [n, g, np.sum(sq), 1]
            score_sum = np.concatenate(score_sum, axis=2)  # [n, g, np.sum(sq), 1]
            p = np.concatenate(p, axis=2)  # [n, g, np.sum(sq), max_skv]
            o = np.concatenate(o, axis=2)  # [n, g, np.sum(sq), d]
            o = np.transpose(o, axes=(2, 0, 1, 3))  # [np.sum(sq), n, g, d]

        else:
            raise Exception("gen_id can only in (0, 1, 2, 3), but got %d" % gen_id)

        self.gen["s"] = s0.astype(np.float32).copy()
        self.gen["score_max"] = score_max.astype(np.float32).copy()
        self.gen["score_sum"] = score_sum.astype(np.float32).copy()
        self.gen["p"] = p.astype(np.float32).copy()
        self.gen["attention_out"] = o.copy()

    def compare(self):
        expect = self.gen["attention_out"]
        actual = self.o_ascend["attention_out"]
        if self.i_test["type"] in {"float32", np.float32}:
            actual = actual.to(ms.float32)
        actual = actual.numpy()
        actual = np.reshape(actual, newshape=expect.shape)
        actual = actual.flatten()
        expect = expect.flatten()
        denom = np.sqrt(np.dot(actual, actual)) * np.sqrt(np.dot(expect, expect))
        cos = np.dot(actual, expect) / (denom + 1e-10)
        print("cosine similarity = ", cos)
        data = [actual, expect]
        nan_inf = [None, None]
        for i in range(2):
            nan_inf[i] = np.isnan(data[i]) + np.isinf(data[i])
            nan_inf[i] = np.sum(nan_inf[i])
        if nan_inf[0] or nan_inf[1]:
            print("nan and inf counts of actual is %d" % nan_inf[0])
            print("nan and inf counts of expect is %d" % nan_inf[1])
            raise Exception("Nan Inf Error")

        err_ratio = 0.05
        err_gate = np.abs(expect) * err_ratio
        diff = np.abs(data[0] - data[1])
        err_cnt = int(np.sum(diff > err_gate))
        if err_cnt > expect.shape[0] * err_ratio:
            raise Exception("err_ratio = err_cnt / all = %d / %d > %f" % (
                err_cnt, expect.shape[0], err_ratio))


class MLANet(Cell):
    def __init__(self, q_head_num, tor, kv_head_num, mask_type):
        super().__init__()
        self.q_head_num = q_head_num
        self.tor = tor
        self.kv_head_num = kv_head_num
        self.mask_type = mask_type

    def construct(self, q_nope, q_rope, ctkv, k_rope, block_tables, mask, deq_scale_qk, deq_scale_pv,
                  q_seq_lens, batch_valid_length):
        return ops.auto_generate.mla(q_nope, q_rope, ctkv, k_rope, block_tables, mask, deq_scale_qk,
                                     deq_scale_pv, q_seq_lens, batch_valid_length, self.q_head_num, self.tor,
                                     self.kv_head_num, self.mask_type)


class MLATest(MLABase):
    def __init__(self, ipt: dict, mode="gen"):
        '''
        ipt: input of one testcase or dict of testcases
        '''
        self.mode = mode

        self.names = list()  # testcases name list
        self.i_test_dict = dict()
        self.check_dynamic_shape(ipt)

        self.net = None
        self.npu_init(MLANet)

        self.i_test = self.i_test_dict[self.names[0]]

        # construct
        np.random.seed(0)  # lock Skv
        for k in self.names:
            print(k, "start")
            self.i_test = self.i_test_dict[k]
            self.gen = dict()
            self.load = dict()
            self.i_construct = dict()
            self.o_ascend = dict()
            self.calc_expect_func()
            self.calc_actual_func()
            self.compare()
            print(k, "success")

    def calc_actual_func(self):
        if self.i_test["type"] == "float32":
            q_type = ms.bfloat16
        else:  # float16
            q_type = ms.float16
        if self.i_test["quant_mode"]:
            kv_type = ms.int8
        else:  # not quant
            kv_type = q_type

        self.i_construct = {
            "query": None,
            "query_rope": None,
            "key_cache": None,
            "key_cache_rope": None,
            "block_tables": None,
            "attn_mask": None,
            "deq_scale_qk": None,
            "deq_scale_pv": None,
            "q_seq_len": None,
            "kv_seq_len": None,
        }

        # query
        if self.i_test["layout"] == "BSH":
            B, Sq, N, G, D = self.gen["query"].shape
            query = np.reshape(self.gen["query"], newshape=[B, Sq, N * G, D])
            B, Sq, N, G, D_ROPE = self.gen["query_rope"].shape
            query_rope = np.reshape(self.gen["query_rope"], newshape=[B, Sq, N * G, D_ROPE])
        elif self.i_test["layout"] == "TH":
            B_Sq, N, G, D = self.gen["query"].shape
            query = np.reshape(self.gen["query"], newshape=[B_Sq, N * G, D])
            B_Sq, N, G, D_ROPE = self.gen["query_rope"].shape
            query_rope = np.reshape(self.gen["query_rope"], newshape=[B_Sq, N * G, D_ROPE])
        else:  # BNSD
            B, N, G, Sq, D = self.gen["query"].shape
            query = np.reshape(self.gen["query"], newshape=[B, N * G, Sq, D])
            B, N, G, Sq, D_ROPE = self.gen["query_rope"].shape
            query_rope = np.reshape(self.gen["query_rope"], newshape=[B, N * G, Sq, D_ROPE])
        self.i_construct["query"] = ms.Tensor(query, dtype=q_type)
        self.i_construct["query_rope"] = ms.Tensor(query_rope, dtype=q_type)
        # key_cache key_cache_rope
        B, MaxSkv, N, _, D = self.gen["key_cache"].shape
        B, MaxSkv, N, _, D_ROPE = self.gen["key_cache_rope"].shape
        block_size = self.i_test["blk_sz"]
        block_num = B * MaxSkv // block_size
        key_cache = np.reshape(
            self.gen["key_cache"],
            newshape=[block_num, block_size, N, D])
        self.i_construct["key_cache"] = ms.Tensor(key_cache, dtype=kv_type)
        key_cache_rope = np.reshape(
            self.gen["key_cache_rope"],
            newshape=[block_num, block_size, N, D_ROPE])
        self.i_construct["key_cache_rope"] = ms.Tensor(key_cache_rope, dtype=kv_type)
        # block_tables
        self.i_construct["block_tables"] = ms.Tensor(self.gen["block_tables"])
        # q_seq_len
        self.i_construct["q_seq_len"] = ms.Tensor(self.gen["q_seq_len"])
        # kv_seq_len
        self.i_construct["kv_seq_len"] = ms.Tensor(self.gen["kv_seq_len"])

        self.o_ascend = {
            "attention_out": None,  # dtype: tensor
        }
        if os.environ.get("ENABLE_PROFILING") == "on":
            self.save_running_data()
        dyn_q_nope_tensor = ms.Tensor(shape=[None] * 3, dtype=ms.bfloat16)
        self.net.set_inputs(q_nope=dyn_q_nope_tensor)
        if "msprof" in self.i_test and self.i_test["msprof"]:
            profiler = Profiler(start_profile=False, output_path="./profiler", data_simplification=False)
            profiler.start()
            for i in range(self.i_test["msprof"]):
                self.o_ascend["attention_out"], _ = self.net(*tuple(self.i_construct.values()))
            profiler.stop()
            profiler.analyse()
        else:
            self.o_ascend["attention_out"], _ = self.net(*tuple(self.i_construct.values()))


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
@pytest.mark.skip_test_in_asdop
def test_paged_attention_mla_0():
    i_test = {
        "type": "float32",
        "kv_mode": "PA",
        "layout": "TH",
        "b": 4,
        "sq": [1, 1, 2, 1],
        "skv": [192, 193, 194, 195],
        "max_skv": 256,
        "nq": 4,
        "nkv": 1,
        "d": 512,
        "d_rope": 64,
        "blk_sz": 128,
        "drop_prop": 0.0,
        "quant_mode": 0,
        "is_alibi": 0,
        "is_amask": 0,
        "is_low_tri": 1,
        "is_mla": 1,
        "msprof": 0
    }
    MLATest(i_test)

