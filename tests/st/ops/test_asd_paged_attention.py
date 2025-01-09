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
import sys
import random
import numpy as np
import math
import pytest
import csv

import mindspore as ms
from mindspore import context, Profiler
from mindspore.nn import Cell
from mindspore.ops.operations.nn_ops import PagedAttention

sys.path.append(__file__.rsplit('/', 2)[0])
from test_paged_attention import PagedAttentionNet, PagedAttentionTest, QuantMethod


class PagedInputData:
    def __init__(self, query, key_cache, value_cache, block_tables, batch_valid_length):
        self.query = query
        self.key_cache = key_cache
        self.value_cache = value_cache
        self.block_tables = block_tables
        self.batch_valid_length = batch_valid_length


def group_matmul(head, kv_head, A, B):
    group_num = head // kv_head
    score = None
    for i in range(kv_head):
        group_score = np.matmul(A[i * group_num: (i + 1) * group_num, :, :].astype(np.float32),
                                B[i: (i + 1), :, :].astype(np.float32)).astype(np.float16)
        if score is None:
            score = group_score
        else:
            score = np.concatenate((score, group_score), 0)
    return score


def ref_masked_attention(query, key, value, scale: float):
    query = query * scale
    query = np.transpose(query, (1, 0, 2))
    key = np.transpose(key, (1, 2, 0))
    sim = group_matmul(query.shape[0], key.shape[0], query, key)

    row_max = np.max(sim, axis=-1, keepdims=True)
    sim -= row_max
    sim = sim.astype("float32")
    sim = np.exp(sim)
    row_sum = np.sum(sim, axis=-1, keepdims=True)
    p = sim / row_sum
    p = p.astype("float16")

    value = np.transpose(value, (1, 0, 2))
    out = group_matmul(query.shape[0], key.shape[0], p, value)
    out = np.transpose(out, (1, 0, 2))
    return out


def ref_single_query_cached_kv_attention(output, paged_input):
    query = paged_input.query
    key_cache = paged_input.key_cache
    value_cache = paged_input.value_cache
    block_tables = paged_input.block_tables
    batch_valid_length = paged_input.batch_valid_length
    num_heads = query.shape[1]
    kv_heads = value_cache.shape[2]
    head_size = value_cache.shape[3]
    block_size = value_cache.shape[1]

    num_input_tokens = query.shape[0]
    for i in range(num_input_tokens):
        q = np.expand_dims(query[i], 0)
        block_table = block_tables[i]
        context_len = int(batch_valid_length[i])

        keys = []
        values = []
        for j in range(context_len):
            block_number = int(block_table[j // block_size])
            block_offset = j % block_size

            k = key_cache[block_number, block_offset, :, :]
            k = k.reshape(kv_heads, head_size)
            keys.append(k)

            v = value_cache[block_number, block_offset, :, :]
            v = v.reshape(kv_heads, head_size)
            values.append(v)
        keys = np.stack(np.array(keys), axis=0)
        values = np.stack(np.array(values), axis=0)
        scale = 1.0 / (head_size**0.5)

        out = ref_masked_attention(q, keys, values, scale)

        out = out.reshape(num_heads, head_size)
        output[i] = out


def generate_data(
        batch_size=4,
        seq_len=1,
        n_head=11,
        kv_heads=1,
        head_dim=128,
        block_size=1024,
        max_seq_len=1024
):
    np.random.seed(0)
    random.seed(a=0)
    num_tokens = batch_size * seq_len
    num_blocks = max_seq_len * batch_size // block_size
    dtype = "float32"
    query = np.random.uniform(-1.0, 1.0,
                              size=(num_tokens, n_head, head_dim)).astype(dtype)

    key_cache = np.random.uniform(-1.0, 1.0, size=(num_blocks, block_size, kv_heads, head_dim)).astype(dtype)
    value_cache = np.random.uniform(-1.0, 1.0, size=(num_blocks, block_size, kv_heads, head_dim)).astype(dtype)

    batch_valid_length = [random.randint(1, max_seq_len) for _ in range(num_tokens)]
    max_context_len = max_seq_len

    max_num_blocks_per_seq = (max_context_len + block_size - 1) // block_size
    block_tables = []
    for i in range(num_tokens):
        n_block = (batch_valid_length[i] + block_size - 1) // block_size
        n_pad_block = max_num_blocks_per_seq - n_block
        block_table = [
            random.randint(0, num_blocks - 1) for _ in range(n_block)
        ]
        if n_pad_block != 0:
            block_table = block_table + ([0] * n_pad_block)
        block_tables.append(block_table)

    batch_valid_length = np.array(batch_valid_length).astype(np.uint64)
    block_tables = np.array(block_tables).astype(np.uint64)

    paged_input = PagedInputData(
        query, key_cache, value_cache, block_tables, batch_valid_length)
    ref_output = np.zeros_like(query)

    ref_single_query_cached_kv_attention(
        ref_output,
        paged_input
    )

    return paged_input, ref_output


class AsdPagedAttentionTest(PagedAttentionTest):
    def __init__(self, ipt: dict, mode="gen"):
        '''
        ipt: input of one testcase or dict of testcases
        '''
        self.mode = mode

        self.names = list()  # testcases name list
        self.i_test_dict = dict()
        self.check_dynamic_shape(ipt)

        self.net = None
        self.npu_init(PagedAttentionNet)

        self.i_test = self.i_test_dict[self.names[0]]
        if self.i_test["is_alibi"]:
            raise Exception("[Error] alibi_mask can only be in PagedAttentionTest or PagedAttentionMaskTest")
        self.set_inputs()

        # construct
        np.random.seed(0)  # lock Skv
        for k in self.names:
            print(k, "start")
            self.i_test = self.i_test_dict[k]
            self.gen = dict()
            self.load = dict()
            self.i_construct = dict()
            self.o_ascend = dict()
            if self.mode == "load":
                self.load_npy()
            self.calc_expect_func()
            self.calc_actual_func()
            if self.mode == "load":
                self.compare_with_npy()
            else:
                self.compare()
            print(k, "success")

    def check_and_load_npy(self, op_id, input_id, in_batch=None):
        root_path = "/data1/zhengzuohe/test_zzh/save_pa/bs"
        batch = self.i_test["load_batch"]
        if in_batch is not None:
            batch = in_batch
        return np.load(os.path.join(root_path + str(batch), input_id + ".npy"))

    def load_npy(self):
        in_id = 0
        id = str(in_id)
        self.load["query"] = self.check_and_load_npy("CellList_" + id, "input.0")
        self.load["key_cache"] = self.check_and_load_npy("CellList_" + id, "input.1")
        self.load["value_cache"] = self.check_and_load_npy("CellList_" + id, "input.2")
        self.load["block_tables"] = self.check_and_load_npy("CellList_" + id, "input.3")
        self.load["batch_valid_length"] = self.check_and_load_npy("CellList_" + id, "input.4")
        self.load["head_num"] = self.check_and_load_npy("CellList_" + id, "input.5")
        self.load["scale_value"] = self.check_and_load_npy("CellList_" + id, "input.6")
        self.load["kv_head_num"] = self.check_and_load_npy("CellList_" + id, "input.7")
        self.load["attention_out"] = self.check_and_load_npy("CellList_" + id, "output.0")
        for name in self.load.keys():
            if len(self.load[name].shape) < 3:
                print(name, self.load[name].shape, self.load[name].dtype, self.load[name])
            else:
                print(name, self.load[name].shape, self.load[name].dtype)

    def compare_with_npy(self):
        expect = self.check_and_load_npy("CellList_0-", "output.0", in_batch=1)
        expect = np.concatenate([expect] * self.i_test["load_batch"])
        actual = self.o_ascend["attention_out"]
        if self.i_test["type"] in {"float32", np.float32}:
            actual = actual.to(ms.float32)
        actual = actual.numpy()
        actual = np.reshape(actual, newshape=expect.shape)
        actual = actual.flatten()
        expect = expect.flatten()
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


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
@pytest.mark.parametrize("ms_dtype", [ms.float16, ms.bfloat16])
@pytest.mark.parametrize('is_dyn', [False])  # , True])
def test_internel_asd_paged_attention(ms_dtype, is_dyn):
    """
    Feature: test internal paged attention
    Description: test internal paged attention
    Expectation: the result is correct
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})
    batch_size = 4
    seq_len = 1
    num_head = 32
    head_dim = 128
    kv_head = 32
    max_seq_len = 1024
    block_size = 16
    scale_value = 1.0 / (head_dim ** 0.5)

    net = PagedAttentionNet(num_head, scale_value, kv_head)

    batch_seq_list = [[batch_size, max_seq_len]]
    if is_dyn:
        dyn_q = ms.Tensor(shape=(None, None, None), dtype=ms_dtype)
        dyn_kv = ms.Tensor(shape=(None, None, None, None), dtype=ms_dtype)
        dyn_block_tables = ms.Tensor(shape=(None, None), dtype=ms.int32)
        dyn_context_lens = ms.Tensor(shape=(None,), dtype=ms.int32)
        net.set_inputs(dyn_q, dyn_kv, dyn_kv, dyn_block_tables, dyn_context_lens)
        batch_seq_list = [
            [batch_size, max_seq_len],
            [batch_size + 1, max_seq_len + 256],
            [batch_size - 1, max_seq_len + 128]]

    for batch_size, max_seq_len in batch_seq_list:
        paged_attention_input, expect = generate_data(
            batch_size, seq_len, num_head, kv_head, head_dim, block_size, max_seq_len)

        query = ms.Tensor(paged_attention_input.query.reshape(batch_size, 1, num_head * head_dim), ms_dtype)
        key_cache = ms.Tensor(paged_attention_input.key_cache, ms_dtype)
        value_cache = ms.Tensor(paged_attention_input.value_cache, ms_dtype)
        block_tables = ms.Tensor(paged_attention_input.block_tables, ms.int32)
        batch_valid_length = ms.Tensor(paged_attention_input.batch_valid_length, ms.int32)

        # enable profiling and skip comparison if repeated more than once
        repeat = 1
        if len(batch_seq_list) == 1 and repeat > 1:
            profiler = Profiler(start_profile=False, output_path="./profiler", data_simplification=False)
            profiler.start()
            for i in range(repeat):
                output = net(query, key_cache, value_cache, block_tables, batch_valid_length)
            profiler.stop()
            profiler.analyse()
            return

        output = net(query, key_cache, value_cache, block_tables, batch_valid_length)
        output = output.asnumpy()

        expect = expect.reshape(-1)
        output = output.astype(np.float32).reshape(-1)

        count = 0
        for _, (output_, expect_) in enumerate(zip(output, expect)):
            if np.abs(output_ - expect_) > np.abs(expect_) * 0.05:
                count = count + 1

        err_ratio = count / len(output)
        print("err_ratio: ", err_ratio)
        assert err_ratio < 0.05


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
@pytest.mark.paged_attention
@pytest.mark.profilable
def test_asd_paged_attention_batch_16_seq_1024_emb_128():
    env_var = os.environ.get('KERNEL_RUN_TIMES')
    i_test = {
        "type": "float16",
        "layout": "BSH",
        "b": 16,
        "sq": 1,
        "skv": "max",
        "max_skv": 1024,
        "nq": 16,
        "nkv": 16,
        "d": 128,
        "blk_sz": 128,
        "drop_prop": 0.0,
        "quant_mode": 0,
        "is_alibi": False,
        "is_amask": False,
        "blk_sparse": 0,
        "msprof": int(env_var) if env_var else 0
    }
    AsdPagedAttentionTest(i_test)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
@pytest.mark.paged_attention
@pytest.mark.profilable
def test_asd_paged_attention_batch_100_seq_128_emb_128():
    env_var = os.environ.get('KERNEL_RUN_TIMES')
    i_test = {
        "type": "float16",
        "layout": "BSH",
        "b": 100,
        "sq": 1,
        "skv": "max",
        "max_skv": 128,
        "nq": 16,
        "nkv": 16,
        "d": 128,
        "blk_sz": 128,
        "drop_prop": 0.0,
        "quant_mode": 0,
        "is_alibi": False,
        "is_amask": False,
        "blk_sparse": 0,
        "msprof": int(env_var) if env_var else 0
    }
    AsdPagedAttentionTest(i_test)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.paged_attention
@pytest.mark.parametrize('is_amask', [False, True])
def test_asd_paged_attention_bsh_lookahead(is_amask):
    env_var = os.environ.get('KERNEL_RUN_TIMES')
    i_test_dict = dict()

    i_test = {
        "type": "float16",
        "layout": "BSH",
        "b": 1,
        "sq": 16,
        "skv": "max",
        "max_skv": 8192,
        "nq": 8,
        "nkv": 8,
        "d": 128,
        "blk_sz": 128,
        "drop_prop": 0.0,
        "quant_mode": 0,
        "is_alibi": False,
        "is_amask": is_amask,
        "blk_sparse": 0,
        "msprof": int(env_var) if env_var else 0
    }
    i_test_dict["dynamic_shape0"] = i_test

    i_test = i_test.copy()
    i_test["sq"] = 32
    i_test_dict["dynamic_shape1"] = i_test

    PagedAttentionTest(i_test_dict)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
@pytest.mark.skip_test_in_internal
@pytest.mark.paged_attention
@pytest.mark.profilable
def test_asd_paged_attention_th_lookahead():
    env_var = os.environ.get('KERNEL_RUN_TIMES')
    i_test = {
        "type": "float16",
        "layout": "TH",
        "b": 2,
        "sq": 16,
        "skv": "rand-1",
        "max_skv": 1024,
        "nq": 8,
        "nkv": 8,
        "d": 128,
        "blk_sz": 16,
        "drop_prop": 0.0,
        "quant_mode": 0,
        "is_alibi": False,
        "is_amask": True,
        "blk_sparse": 0,
        "msprof": int(env_var) if env_var else 0
    }
    AsdPagedAttentionTest(i_test)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
@pytest.mark.paged_attention
@pytest.mark.profilable
def test_asd_paged_attention_fake_lookahead():
    env_var = os.environ.get('KERNEL_RUN_TIMES')
    i_test = {
        "type": "float16",
        "layout": "BSH",
        "b": 8,
        "sq": 1,
        "skv": "rand-1",
        "max_skv": 1024,
        "nq": 8,
        "nkv": 8,
        "d": 128,
        "blk_sz": 16,
        "drop_prop": 0.0,
        "quant_mode": 0,
        "is_alibi": False,
        "is_amask": True,
        "blk_sparse": 0,
        "msprof": int(env_var) if env_var else 0
    }
    AsdPagedAttentionTest(i_test)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
@pytest.mark.skip_test_in_asdop
@pytest.mark.paged_attention
@pytest.mark.profilable
def test_paged_attention_asd_quant():
    env_var = os.environ.get('KERNEL_RUN_TIMES')
    i_test = {
        "type": "float16",
        "layout": "BSH",
        "b": 8,
        "sq": 1,
        "skv": 1024,
        "max_skv": 4096,
        "nq": 8,
        "nkv": 8,
        "d": 128,
        "blk_sz": 16,
        "drop_prop": 0.0,
        "quant_mode": 1,
        "is_alibi": False,
        "is_amask": False,
        "blk_sparse": 0,
        "quant_method": QuantMethod.INT_CUBE,
        "msprof": int(env_var) if env_var else 0
    }
    PagedAttentionTest(i_test)


@pytest.mark.skip
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
@pytest.mark.paged_attention
@pytest.mark.profilable
def test_asd_paged_attention_load_npy():
    env_var = os.environ.get('KERNEL_RUN_TIMES')
    batch = 4
    max_seq = 64 * 128 // batch
    i_test = {
        "type": "float32",
        "layout": "BSH",
        "b": batch,
        "sq": 1,
        "skv": "rand-b",
        "max_skv": max_seq,
        "nq": 32,
        "nkv": 2,
        "d": 128,
        "blk_sz": 128,
        "drop_prop": 0.0,
        "quant_mode": 0,
        "is_alibi": False,
        "is_amask": False,
        "blk_sparse": 0,
        "msprof": int(env_var) if env_var else 0,
        "load_batch": batch,
    }
    AsdPagedAttentionTest(i_test, mode="load")
