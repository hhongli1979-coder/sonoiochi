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
def sub_forward_func(x, y):
    return ops.auto_generate.sub(x, y)


@test_utils.run_with_cell
def sub_backward_func(x, y):
    return ops.grad(sub_forward_func, (0,))(x, y)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_sub_forward(mode):
    """
    Feature: Ops.
    Description: test op avg pool.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.array([1, 2, 3]), ms.float32)
    y = ms.Tensor(np.array([4, 5, 6]), ms.float32)
    out = sub_forward_func(x, y)
    expect = np.array([-3, -3, -3]).astype(np.float32)
    assert np.allclose(out.asnumpy(), expect, rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_sub_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op avg pool.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.array([1, 2, 3]), ms.float32)
    y = ms.Tensor(np.array([4, 5, 6]), ms.float32)
    grad = sub_backward_func(x, y)
    expect = np.array([1, 1, 1]).astype(np.float32)
    assert np.allclose(grad.asnumpy(), expect, rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_sub_vmap(mode):
    """
    Feature: test vmap function.
    Description: test avgpool op vmap.
    Expectation: expect correct result.
    """
    in_axes = (-1, -1)
    ms.context.set_context(mode=mode)
    x = ms.Tensor(
        (1 + np.arange(1 * 2 * 3 * 4 * 3 * 3)).reshape(1, 2, 3, 3, 4,
                                                       3).astype(np.float32))
    y = ms.Tensor(
        np.arange(1 * 2 * 3 * 4 * 3 * 3).reshape(1, 2, 3, 3, 4,
                                                 3).astype(np.float32))
    nest_vmap = ops.vmap(ops.vmap(sub_backward_func,
                                  in_axes=in_axes,
                                  out_axes=0),
                         in_axes=in_axes,
                         out_axes=0)
    out = nest_vmap(x, y)
    print("out:", out)
    expect = np.ones((3, 4, 1, 2, 3, 3)).astype(np.float32)
    assert np.allclose(out.asnumpy(), expect, rtol=1e-4, atol=1e-4)
