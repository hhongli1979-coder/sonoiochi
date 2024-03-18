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

import random
import numpy as np
import mindspore as ms

MAX_SEQ_LEN = 1024


class PagedInputData:
    def __init__(self, query, key_cache, value_cache, block_tables, context_lens):
        self.query = query
        self.key_cache = key_cache
        self.value_cache = value_cache
        self.block_tables = block_tables
        self.context_lens = context_lens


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
    context_lens = paged_input.context_lens
    num_heads = query.shape[1]
    kv_heads = value_cache.shape[2]
    head_size = value_cache.shape[3]
    block_size = value_cache.shape[1]

    num_input_tokens = query.shape[0]
    for i in range(num_input_tokens):
        q = np.expand_dims(query[i], 0)
        block_table = block_tables[i]
        context_len = int(context_lens[i])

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
        num_blocks=16
):
    num_tokens = batch_size * seq_len
    dtype = "float32"
    query = np.random.uniform(-1.0, 1.0,
                              size=(num_tokens, n_head, head_dim)).astype(dtype)

    key_cache = np.random.uniform(-1.0, 1.0, size=(num_blocks, block_size, kv_heads, head_dim)).astype(dtype)
    value_cache = np.random.uniform(-1.0, 1.0, size=(num_blocks, block_size, kv_heads, head_dim)).astype(dtype)

    context_lens = [random.randint(1, MAX_SEQ_LEN) for _ in range(num_tokens)]
    max_context_len = 4096

    max_num_blocks_per_seq = (max_context_len + block_size - 1) // block_size
    block_tables = []
    for i in range(num_tokens):
        n_block = (context_lens[i] + block_size - 1) // block_size
        n_pad_block = max_num_blocks_per_seq - n_block
        block_table = [
            random.randint(0, num_blocks - 1) for _ in range(n_block)
        ]
        if n_pad_block != 0:
            block_table = block_table + ([0] * n_pad_block)
        block_tables.append(block_table)

    context_lens = np.array(context_lens).astype(np.uint64)
    block_tables = np.array(block_tables).astype(np.uint64)

    paged_input = PagedInputData(
        query, key_cache, value_cache, block_tables, context_lens)
    ref_output = np.zeros_like(query)

    ref_single_query_cached_kv_attention(
        ref_output,
        paged_input
    )

    return paged_input, ref_output


class PagedAttention(ms.nn.Cell):
    def __init__(self, num_head, scale_value, kv_head):
        super().__init__()
        self.paged_attention = ms.ops.PagedAttention(
            num_head, scale_value, kv_head)

    def construct(self, query, key_cache, value_cache, block_tables, context_lens):
        output = self.paged_attention(
            query, key_cache, value_cache, block_tables, context_lens)
        return output


def test_internel_paged_attention_bfloat16():
    """
    Feature: test internal paged attention with bf16
    Description: test internal paged attention with bf16
    Expectation: the result is correct
    """
    batch_size = 4
    seq_len = 1
    num_head = 32
    head_dim = 128
    kv_head = 32
    num_blocks = 1024
    block_size = 16

    paged_attention_input, expect = generate_data(
        batch_size, seq_len, num_head, kv_head, head_dim, block_size, num_blocks)

    query = ms.Tensor(paged_attention_input.query.reshape(
        batch_size, num_head, head_dim), ms.bfloat16)
    key_cache = ms.Tensor(paged_attention_input.key_cache, ms.bfloat16)
    value_cache = ms.Tensor(paged_attention_input.value_cache, ms.bfloat16)
    block_tables = ms.Tensor(paged_attention_input.block_tables, ms.int64)
    context_lens = ms.Tensor(paged_attention_input.context_lens, ms.int64)

    scale_value = 1.0 / (head_dim ** 0.5)
    paged_attention = PagedAttention(num_head, scale_value, kv_head)
    ms_output = paged_attention(
        query, key_cache, value_cache, block_tables, context_lens)
    ms_output = ms_output.astype(ms.float32).asnumpy()

    expect = expect.reshape(-1)
    ms_output = ms_output.astype(np.float32).reshape(-1)

    count = 0
    for index in range(0, len(ms_output)):
        if np.abs(ms_output[index] - expect[index]) > np.abs(expect[index]) * 0.05:
            count = count + 1

    err_ratio = count / len(ms_output)
    print("err_ratio: ", err_ratio)
    assert err_ratio < 0.05
