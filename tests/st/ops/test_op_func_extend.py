# Copyright 2023 Huawei Technologies Co., Ltd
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
import numpy as np
import mindspore as ms
from mindspore._c_expression import ReduceSumPrim_, AvgPoolPrim_, PowPrim_


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
def test_reduce_sum():
    """
    Feature: Op function api.
    Description: Test ReduceSum.
    Expectation: No exception.
    """
    reduce_sum_ = ReduceSumPrim_()

    @ms.jit
    def func(x, axis):
        return reduce_sum_(x, axis, False, False)

    x = ms.Tensor(np.random.randn(2, 3), ms.float32)
    axis = 1
    out = func(x, axis)
    print(out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
def test_avg_pool():
    """
    Feature: Op function api.
    Description: Test AvgPool.
    Expectation: No exception.
    """
    avg_pool_ = AvgPoolPrim_()

    @ms.jit
    def func(x):
        return avg_pool_(x, 1, 1, "VALID", "NCHW")

    x = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 3, 4), ms.float32)
    out = func(x)
    print(out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
def test_pow():
    """
    Feature: Op function api.
    Description: Test Pow.
    Expectation: No exception.
    """
    pow_ = PowPrim_()

    @ms.jit
    def func(x, y):
        return pow_(x, y)

    out = func(ms.Tensor(1), 2)
    print(out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
def test_reduce_sum_create_instance():
    """
    Feature: Op function api.
    Description: Test ReduceSum.
    Expectation: No exception.
    """
    @ms.jit
    def func(x, axis):
        return ReduceSumPrim_()(x, axis, False, False)

    x = ms.Tensor(np.random.randn(2, 3), ms.float32)
    axis = 1
    out = func(x, axis)
    print(out)
