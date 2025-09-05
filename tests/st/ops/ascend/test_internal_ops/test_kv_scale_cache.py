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
"""
Test KvScaleCache plugin custom ops.
"""
import os
from enum import Enum
import numpy as np
import pytest
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor, context, Parameter
from mindspore.ops.operations.nn_ops import KvScaleCache

from tests.mark_utils import arg_mark


class CacheConfig(Enum):
    KEY_VALUE_CACHE = 0
    KEY_CACHE = 1
    KEY_VALUE_CACHE_KVSCALE_CACHE = 2


class KvScaleCacheNet(nn.Cell):
    """
    KvScaleCache.
    """

    def __init__(self):
        super().__init__()
        self.kv_scale_cache = KvScaleCache()

    def construct(self, key_scale=None, value_scale=None, batch_valid_length=None, key_value_scale_cache=None,
                  cache_mode=0):
        out = self.kv_scale_cache(key_scale, value_scale,
                                  key_value_scale_cache, batch_valid_length, cache_mode)
        return out


def check_prefill(k_scal, v_scal, kv_scale_cache, batch_valid_len):
    last_seqls: int = 0
    index: int = 0
    print("-----check_prefill-------------")
    print("k_scal:", k_scal)
    print("kv_scale_cache:", kv_scale_cache.astype(ms.float32).asnumpy())
    for seql in batch_valid_len.asnumpy():
        print("----------------index: ", index, ", seql: ", seql)

        k_golden = k_scal.astype(
            ms.float32).reshape(-1).asnumpy()[last_seqls: (last_seqls+seql)]
        v_golden = v_scal.astype(
            ms.float32).reshape(-1).asnumpy()[last_seqls: (last_seqls+seql)]
        k_out = kv_scale_cache.astype(ms.float32).asnumpy()[
            :1, index: (index+1), :seql].reshape(-1)
        v_out = kv_scale_cache.astype(ms.float32).asnumpy()[
            1:2, index: (index+1), :seql].reshape(-1)
        # 确认输出非0数值个数，跟 seql 大小相同。
        print("k_golden:", k_golden)
        print(kv_scale_cache.astype(ms.float32).asnumpy()
              [:1, index: (index+1), :].reshape(-1))
        np.testing.assert_allclose(k_golden, k_out, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(v_golden, v_out, rtol=1e-4, atol=1e-4)
        index = index + 1
        last_seqls = last_seqls + seql


def check_decode(k_scal, v_scal, kv_scale_cache, batch_valid_len):
    index: int = 0
    print("-----check_decode-------------")
    for i in batch_valid_len:
        k_golden = k_scal.astype(ms.float32).asnumpy()[
            index:index+1].reshape(-1)
        k_out = kv_scale_cache[0:1, index:index+1, i-1:i].asnumpy().reshape(-1)
        print("k_golden:", k_golden)
        print("k_out:", k_out)
        v_golden = v_scal.astype(ms.float32).asnumpy()[
            index:index+1].reshape(-1)
        v_out = kv_scale_cache[1:2, index:index+1, i-1:i].asnumpy().reshape(-1)
        np.testing.assert_allclose(k_golden, k_out, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(v_golden, v_out, rtol=1e-4, atol=1e-4)
        index = index + 1


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('np_dtype', [np.float32])
@pytest.mark.parametrize('mode', [context.GRAPH_MODE])
def test_reshape_and_cache_kv_scale_prefill(np_dtype, mode):
    """
    Feature: Test KvScaleCache.
    Description: Test float32 inputs.
    Expectation: Assert that results are consistent with numpy.
    """
    if "ASCEND_HOME_PATH" not in os.environ:
        os.environ['ASCEND_HOME_PATH'] = "/usr/local/Ascend/latest"
    context.set_context(device_target="Ascend", mode=mode)
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})

    net = KvScaleCacheNet()

    batch_valid_len = [2, 4, 8, 49144]
    k_scale_shape = (1, int(np.sum(batch_valid_len)))
    kv_scale_cache_shape = (
        2, int(np.size(batch_valid_len)), int(np.max(batch_valid_len)))
    print("-------------塑造数据规格----START-")
    print("batch_valid_len: ", batch_valid_len)
    print("k_scale_shape: ", k_scale_shape)
    print("v_scale_shape: ", k_scale_shape)
    print("kv_scale_cache_shape: ", kv_scale_cache_shape)
    print("-------------塑造数据规格----END-")

    k_scale_np = np.random.rand(*k_scale_shape).astype(np.float32)
    v_scale_np = np.random.rand(*k_scale_shape).astype(np.float32)
    batch_valid_len_np = np.array(batch_valid_len)
    kv_scale_cache_np = np.zeros(kv_scale_cache_shape, np_dtype)
    k_scale_tensor = Tensor(k_scale_np, dtype=ms.float32)
    v_scale_tensor = Tensor(v_scale_np, dtype=ms.float32)
    batch_valid_len_tensor = Tensor(batch_valid_len_np, dtype=ms.int32)
    kv_scale_cache_tensor = Parameter(
        Tensor(kv_scale_cache_np, dtype=ms.float32))
    _ = net(key_scale=k_scale_tensor, value_scale=v_scale_tensor,
            batch_valid_length=batch_valid_len_tensor, key_value_scale_cache=kv_scale_cache_tensor, cache_mode=1)
    check_prefill(k_scale_tensor, v_scale_tensor,
                  kv_scale_cache_tensor, batch_valid_len_tensor)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('np_dtype', [np.float32])
@pytest.mark.parametrize('mode', [context.GRAPH_MODE])
def test_reshape_and_cache_kv_scale_decode(np_dtype, mode):
    """
    Feature: Test KvScaleCache.
    Description: Test float32 inputs.
    Expectation: Assert that results are consistent with numpy.
    """
    if "ASCEND_HOME_PATH" not in os.environ:
        os.environ['ASCEND_HOME_PATH'] = "/usr/local/Ascend/latest"
    context.set_context(device_target="Ascend", mode=mode)
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})

    net = KvScaleCacheNet()

    batch_valid_len = [2, 4, 8, 32]
    k_scale_shape = (np.size(batch_valid_len), 1)
    kv_scale_cache_shape = (
        2, int(np.size(batch_valid_len)), int(np.max(batch_valid_len)))
    print("-------------塑造数据规格----START-")
    print("batch_valid_len: ", batch_valid_len)
    print("k_scale_shape: ", k_scale_shape)
    print("v_scale_shape: ", k_scale_shape)
    print("kv_scale_cache_shape: ", kv_scale_cache_shape)
    print("-------------塑造数据规格----END-")

    k_scale_np = np.random.rand(*k_scale_shape).astype(np.float32)
    v_scale_np = np.random.rand(*k_scale_shape).astype(np.float32)
    batch_valid_len_np = np.array(batch_valid_len)
    kv_scale_cache_np = np.zeros(kv_scale_cache_shape, np_dtype)
    k_scale_tensor = Tensor(k_scale_np, dtype=ms.float32)
    v_scale_tensor = Tensor(v_scale_np, dtype=ms.float32)
    batch_valid_len_tensor = Tensor(batch_valid_len_np, dtype=ms.int32)
    kv_scale_cache_tensor = Parameter(
        Tensor(kv_scale_cache_np, dtype=ms.float32))
    _ = net(key_scale=k_scale_tensor, value_scale=v_scale_tensor,
            batch_valid_length=batch_valid_len_tensor, key_value_scale_cache=kv_scale_cache_tensor, cache_mode=0)
    check_decode(k_scale_tensor, v_scale_tensor,
                 kv_scale_cache_tensor, batch_valid_len_tensor)
