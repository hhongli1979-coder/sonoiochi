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

import numpy as np
from numpy import allclose
import pytest

from mindspore import ops
import mindspore as ms
import test_utils


@test_utils.run_with_cell
def digamma_forward_func(x):
    return ops.auto_generate.digamma(x)


@test_utils.run_with_cell
def digamma_backward_func(x):
    return ops.grad(digamma_forward_func, (0,))(x)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_digamma_forward(mode):
    """
    Feature: Ops.
    Description: test op digamma.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor([1.5, 0.5, 9], ms.float16)
    out = digamma_forward_func(x)
    print("out:", out)
    expect = np.array([0.0365, -1.964, 2.14], np.float16)
    assert allclose(out.asnumpy(), expect, rtol=1e-3, atol=1e-3)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_digamma_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op digamma.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor([[1.3, 2.5, -2.1], [-4.7, 2.5, 1.0]], ms.float32)
    grads = digamma_backward_func(x)
    expect = np.array([[1.13425350e+00, 4.90357727e-01, 1.02975929e+02],
                       [1.48876781e+01, 4.90357727e-01, 1.64493406e+00]]).astype(np.float32)
    assert allclose(grads.asnumpy(), expect, rtol=1e-4, atol=1e-4)
