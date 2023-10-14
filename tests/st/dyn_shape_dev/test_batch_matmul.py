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
def batch_matmul_forward_func(x, y):
    return ops.auto_generate.batch_matmul(x, y)


@test_utils.run_with_cell
def batch_matmul_backward_func(x, y):
    return ops.grad(batch_matmul_forward_func, (0,))(x, y)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE])
def test_batch_matmul_forward(mode):
    """
    Feature: Ops.
    Description: test op batch matmul.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    ms.context.set_context(precompile_only=True)
    x = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 3, 4), ms.float32)
    y = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 4, 3), ms.float32)
    out = batch_matmul_forward_func(x, y)
    print(f"out:{out}")


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE])
def test_batch_matmul_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op avg pool.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    ms.context.set_context(precompile_only=True)
    x = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 3, 4), ms.float32)
    y = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 4, 3), ms.float32)
    grads = batch_matmul_backward_func(x, y)
    print("grads:", grads)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE])
def test_batch_matmul_vmap(mode):
    """
    Feature: test vmap function.
    Description: test avgpool op vmap.
    Expectation: expect correct result.
    """
    in_axes = (-1, -1)
    ms.context.set_context(mode=mode)
    ms.context.set_context(precompile_only=True)
    x = ms.Tensor(
        np.arange(1 * 3 * 3 * 4 * 2 * 1).reshape(1, 3, 3, 4, 2,
                                                 1).astype(np.float32))
    y = ms.Tensor(
        np.arange(1 * 3 * 3 * 4 * 2 * 1).reshape(1, 3, 4, 3, 2,
                                                 1).astype(np.float32))
    nest_vmap = ops.vmap(ops.vmap(batch_matmul_forward_func,
                                  in_axes=in_axes,
                                  out_axes=0),
                         in_axes=in_axes,
                         out_axes=0)
    out = nest_vmap(x, y)
    print("out:", out)
