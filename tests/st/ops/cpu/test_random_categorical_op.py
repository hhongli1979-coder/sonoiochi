# Copyright 2020 Huawei Technologies Co., Ltd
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

import pytest
import time
import numpy as np

import mindspore.context as context
import mindspore.nn as nn
import mindspore as ms
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.ops.functional import vmap
from mindspore.common.api import ms_function


class RCnet(nn.Cell):
    def __init__(self, num_sample, seed=0, dtype=ms.int64):
        super(RCnet, self).__init__()
        self.rc = P.RandomCategorical(dtype)
        self.num_sample = num_sample
        self.seed = seed

    def construct(self, logits):
        return self.rc(logits, self.num_sample, self.seed)


TARGET = "CPU"


def test_rc_graph_fp16_int64():
    context.set_context(mode=context.GRAPH_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 3, 2, 4, 4, 4, 3, 4, 1, 3], [4, 3, 2, 4, 4, 4, 3, 4, 1, 3]], dtype=np.int64)

    random_cateogoric = RCnet(num_sample, seed, dtype)
    output = random_cateogoric(x)
    diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


def test_rc_graph_fp32_int64():
    context.set_context(mode=context.GRAPH_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float32)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 3, 2, 4, 4, 4, 3, 4, 1, 3], [4, 3, 2, 4, 4, 4, 3, 4, 1, 3]], dtype=np.int64)

    random_cateogoric = RCnet(num_sample, seed, dtype)
    output = random_cateogoric(x)
    diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


def test_rc_graph_fp64_int64():
    context.set_context(mode=context.GRAPH_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float64)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 3, 2, 4, 4, 4, 3, 4, 1, 3], [4, 3, 2, 4, 4, 4, 3, 4, 1, 3]], dtype=np.int64)

    random_cateogoric = RCnet(num_sample, seed, dtype)
    output = random_cateogoric(x)
    diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


def test_rc_graph_fp16_int16():
    context.set_context(mode=context.GRAPH_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int16
    expect = np.array([[4, 3, 2, 4, 4, 4, 3, 4, 1, 3], [4, 3, 2, 4, 4, 4, 3, 4, 1, 3]], dtype=np.int16)

    random_cateogoric = RCnet(num_sample, seed, dtype)
    output = random_cateogoric(x)
    diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


def test_rc_graph_fp16_int32():
    context.set_context(mode=context.GRAPH_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int32
    expect = np.array([[4, 3, 2, 4, 4, 4, 3, 4, 1, 3], [4, 3, 2, 4, 4, 4, 3, 4, 1, 3]], dtype=np.int32)

    random_cateogoric = RCnet(num_sample, seed, dtype)
    output = random_cateogoric(x)
    diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


def test_rc_pynative_fp16_int64():
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 3, 2, 4, 4, 4, 3, 4, 1, 3], [4, 3, 2, 4, 4, 4, 3, 4, 1, 3]], dtype=np.int64)

    output = P.RandomCategorical(dtype)(x, num_sample, seed)
    diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


def test_rc_pynative_fp32_int64():
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float32)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 3, 2, 4, 4, 4, 3, 4, 1, 3], [4, 3, 2, 4, 4, 4, 3, 4, 1, 3]], dtype=np.int64)

    output = P.RandomCategorical(dtype)(x, num_sample, seed)
    diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


def test_rc_pynative_fp64_int64():
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float64)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 3, 2, 4, 4, 4, 3, 4, 1, 3], [4, 3, 2, 4, 4, 4, 3, 4, 1, 3]], dtype=np.int64)

    output = P.RandomCategorical(dtype)(x, num_sample, seed)
    diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


def test_rc_pynative_fp16_int16():
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int16
    expect = np.array([[4, 3, 2, 4, 4, 4, 3, 4, 1, 3], [4, 3, 2, 4, 4, 4, 3, 4, 1, 3]], dtype=np.int16)

    output = P.RandomCategorical(dtype)(x, num_sample, seed)
    diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


def test_rc_pynative_fp16_int32():
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int32
    expect = np.array([[4, 3, 2, 4, 4, 4, 3, 4, 1, 3], [4, 3, 2, 4, 4, 4, 3, 4, 1, 3]], dtype=np.int32)

    output = P.RandomCategorical(dtype)(x, num_sample, seed)
    diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


def test_rc_graph_fp16_int64_tensor():
    context.set_context(mode=context.GRAPH_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 3, 2, 4, 4, 4, 3, 4, 1, 3], [4, 3, 2, 4, 4, 4, 3, 4, 1, 3]], dtype=np.int64)

    output = x.random_categorical(num_sample, seed, dtype)
    diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


def test_rc_native_fp16_int64_tensor():
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 3, 2, 4, 4, 4, 3, 4, 1, 3], [4, 3, 2, 4, 4, 4, 3, 4, 1, 3]], dtype=np.int64)

    output = x.random_categorical(num_sample, seed, dtype)
    diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


def test_rc_graph_fp16_int64_functional():
    context.set_context(mode=context.GRAPH_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 3, 2, 4, 4, 4, 3, 4, 1, 3], [4, 3, 2, 4, 4, 4, 3, 4, 1, 3]], dtype=np.int64)

    output = F.random_categorical(x, num_sample, seed, dtype)
    diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


def test_rc_native_fp16_int64_functional():
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 3, 2, 4, 4, 4, 3, 4, 1, 3], [4, 3, 2, 4, 4, 4, 3, 4, 1, 3]], dtype=np.int64)

    output = F.random_categorical(x, num_sample, seed, dtype)
    diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


@pytest.mark.parametrize('dtype', [ms.int32])
def test_rc_native_fp32_int64_vmap_functional(dtype):
    """
    Feature: Ger cpu kernel
    Description: test the rightness of Ger cpu kernel vmap feature.
    Expectation: Success.
    """

    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    def ger_func(x, num_sample, seed):
        """ger_func"""
        return P.RandomCategorical(dtype)(x, num_sample, seed)

    @ms_function
    def manually_batched(x, num_sample, seed):
        """manually_batched"""
        output = []
        for i in range(x.shape[0]):
            output.append(ger_func(x[i], num_sample, seed))
        return F.stack(output)

    x = Tensor(np.array(np.random.uniform(-1, 1, (100, 5, 5))), ms.float32)
    num_sample = 10
    seed = 5
    start_time = time.perf_counter()
    output_vmap = vmap(ger_func, in_axes=(0, None, None))(x, num_sample, seed)
    vmap_time = time.perf_counter() - start_time

    start_time_manually = time.perf_counter()
    output_manually = manually_batched(x, num_sample, seed)
    manually_time = time.perf_counter() - start_time_manually

    assert vmap_time < manually_time
    diff = output_vmap.asnumpy() - output_manually.asnumpy()
    assert np.all(diff == 0)


if __name__ == '__main__':
    test_rc_native_fp32_int64_vmap_functional()
