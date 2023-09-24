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

from mindspore import ops
import mindspore as ms



@ms.jit
def pad_v3_forward_func(x, paddings, constant_value):
    return ops.auto_generate.pad_v3(x, paddings, constant_value=0, mode="CONSTANT", paddings_contiguous=True)


@ms.jit
def pad_v3_backward_func(paddings, constant_value):
    return ops.grad(pad_v3_forward_func, (0,))(paddings, constant_value)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
def test_pad_v3_forward():
    """
    Feature: Ops.
    Description: test op pad v3.
    Expectation: expect correct result.
    """
    ms.context.set_context(precompile_only=True)
    x = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 3, 4), ms.float32)
    paddings = ms.Tensor(np.arange(1).reshape(1), ms.float32)
    constant_value = ms.Tensor(np.array([0]))
    out = pad_v3_forward_func(x, paddings, constant_value)
    print("out:", out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
def test_pad_v3_backward():
    """
    Feature: Auto grad.
    Description: test auto grad of op pad v3.
    Expectation: expect correct result.
    """
    ms.context.set_context(precompile_only=True)
    paddings = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 3, 4), ms.float32)
    constant_value = ms.Tensor(np.array([0]))
    grads = pad_v3_backward_func(paddings, constant_value)
    print("grads:", grads)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
def test_pad_v3_vmap():
    """
    Feature: test vmap function.
    Description: test avgpool op vmap.
    Expectation: expect correct result.
    """
    in_axes = -1
    ms.context.set_context(precompile_only=True)
    x = ms.Tensor(np.random.randn(1, 1, 6, 6, 3, 6).astype(np.float32))
    nest_vmap = ops.vmap(ops.vmap(pad_v3_forward_func, in_axes=in_axes, out_axes=0), in_axes=in_axes, out_axes=0)
    out = nest_vmap(x)
    print("out:", out)
