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
from mindspore import ops, Tensor


@ms.jit
def eye_forward_func(n, m, dtype):
    return ops.auto_generate.eye_(n, m, dtype)


@ms.jit
def eye_backward_func(n, m, dtype):
    return ops.grad(eye_forward_func, (0,))(n, m, dtype)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
def test_eye_forward():
    """
    Feature: Ops.
    Description: test op eye.
    Expectation: expect correct result.
    """
    n = 2
    m = 2
    dtype = ms.int32
    output = eye_forward_func(n, m, dtype)
    expect = [[1, 0], [0, 1]]
    assert np.allclose(output.asnumpy(), expect, rtol=0.001)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
def test_eye_backward():
    """
    Feature: Auto grad.
    Description: test auto grad of op eye.
    Expectation: expect correct result.
    """
    n = 2
    m = 2
    dtype = ms.int32
    output = eye_backward_func(n, m, dtype)
    expect = ()
    assert output == expect
