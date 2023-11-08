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
from mindspore import Tensor
import mindspore as ms


@test_utils.run_with_cell
def ger_forward_func(x1, x2):
    return ops.auto_generate.ger(x1, x2)


@test_utils.run_with_cell
def ger_backward_func(x1, x2):
    return ops.grad(ger_forward_func, (0,))(x1, x2)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE])
def test_ger_forward(mode):
    """
    Feature: Ops.
    Description: test op ger.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x1 = Tensor(np.array([1.0, 2.0, 3.0, 4.0]).astype(np.float32))
    x2 = Tensor(np.array([1.0, 2.0, 3.0]).astype(np.float32))
    out = ger_forward_func(x1, x2)
    expect = np.array([[1., 2., 3.],
                       [2., 4., 6.],
                       [3., 6., 9.],
                       [4., 8., 12.]]).astype('float32')
    print("forward:", out)
    assert np.allclose(out.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE])
def test_ger_backward(mode):
    """
    Feature: Auto grad.
    Description: ger operator has no grads.
    Expectation: expect throw error.
    """
    ms.context.set_context(mode=mode)
    x1 = Tensor(np.array([1.0, 2.0, 3.0, 4.0]).astype(np.float32))
    x2 = Tensor(np.array([1.0, 2.0, 3.0]).astype(np.float32))
    out = ger_backward_func(x1, x2)
    expect = np.array([6, 6, 6, 6]).astype('float32')
    print("forward:", out)
    assert np.allclose(out.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE])
def test_ger_vmap(mode):
    """
    Feature: test vmap function.
    Description: test avgpool op vmap.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x1 = Tensor(np.array([[1.0, 2.0, 3.0, 4.0]]).astype(np.float32))
    x2 = Tensor(np.array([[1.0, 2.0, 3.0, 4.0]]).astype(np.float32))
    nest_vmap = ops.vmap(ger_forward_func, in_axes=-1)
    out = nest_vmap(x1, x2)
    print("vmap out: ", out)
    expect = np.array([[[1.]], [[4.]], [[9.]], [[16.]]]).astype(np.float32)
    assert np.allclose(out.asnumpy(), expect, rtol=1e-4, atol=1e-4)
