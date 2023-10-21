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
import pytest
import test_utils

from mindspore import ops
import mindspore as ms


@test_utils.run_with_cell
def less_equal_forward_func(x, y):
    return ops.auto_generate.less_equal(x, y)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE])
def test_less_equal_forward(mode):
    """
    Feature: Ops.
    Description: test op less_equal.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.array([1, 2, 3]), ms.int32)
    y = ms.Tensor(np.array([1, 1, 4]), ms.int32)
    out = less_equal_forward_func(x, y)
    expect = np.array([True, False, True], dtype=np.bool)
    assert np.allclose(out.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE])
def test_less_equal_vmap(mode):
    """
    Feature: test vmap function.
    Description: test less_equal op vmap.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.array([[1, 2, 3], [1, 2, 3]]), ms.int32)
    y = ms.Tensor(np.array([[1, 1, 4], [1, 1, 4]]), ms.int32)
    nest_vmap = ops.vmap(less_equal_forward_func)
    out = nest_vmap(x, y)
    expect = np.array([[True, False, True], [True, False, True]], dtype=np.bool)
    assert np.allclose(out.asnumpy(), expect, rtol=1e-4, atol=1e-4)
