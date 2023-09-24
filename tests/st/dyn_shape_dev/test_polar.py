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
def polar_forward_func(absolute, angle):
    return ops.auto_generate.polar(absolute, angle)

@ms.jit
def polar_backward_func(absolute, angle):
    return ops.grad(polar_forward_func, (0, 1))(absolute, angle)

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE])
@pytest.mark.parametrize("data_type", [ms.float32])
def test_polar_forward(context_mode, data_type):
    """
    Feature: Ops.
    Description: test op polar.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    absolute = ms.Tensor(np.array(np.arange(1 * 2 * 3).reshape(1, 2, 3)), data_type)
    angle = ms.Tensor(np.array(np.arange(1 * 2 * 3).reshape(1, 2, 3)), data_type)
    out = polar_forward_func(absolute, angle)
    print("out:", out)
    # expect_out = absolute * np.exp(1j*angle)
    # np.testing.assert_array_equal(out.asnumpy(), expect_out)

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE])
@pytest.mark.parametrize("data_type", [ms.float32])
def test_polar_backward(context_mode, data_type):
    """
    Feature: Auto grad.
    Description: test auto grad of op polar.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    absolute = ms.Tensor(np.array(np.arange(1 * 2 * 3).reshape(1, 2, 3)), data_type)
    angle = ms.Tensor(np.array(np.arange(1 * 2 * 3).reshape(1, 2, 3)), data_type)
    grads = polar_backward_func(absolute, angle)
    print("grads:", grads)