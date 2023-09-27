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
from mindspore import Tensor
import mindspore as ms


@ms.jit
def hypot_forward_func(x1, x2):
    return ops.auto_generate.hypot(x1, x2)


@ms.jit
def hypot_backward_func(x1, x2):
    return ops.grad(hypot_forward_func, (0,))(x1, x2)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
def test_hypot_forward():
    """
    Feature: Ops.
    Description: test op hypot.
    Expectation: expect correct result.
    """
    x1 = Tensor(np.array([3.0, 5.0, 7.0]).astype(np.float32))
    x2 = Tensor(np.array([4.0, 12.0, 24.0]).astype(np.float32))
    except_out = np.array([0.0, 5.0e-1, 1.0])
    out = hypot_forward_func(x1, x2)
    print("out:", out)
    print("except_out:", except_out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
def test_hypot_backward():
    """
    Feature: Auto grad.
    Description: test auto grad of op hypot.
    Expectation: expect correct result.
    """
    x1 = Tensor(np.array([3.0, 5.0, 7.0]).astype(np.float32))
    x2 = Tensor(np.array([4.0, 12.0, 24.0]).astype(np.float32))
    grads = hypot_backward_func(x1, x2)
    print("grads:", grads)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
def test_hypot_vmap():
    """
    Feature: test vmap function.
    Description: test hypot op vmap.
    Expectation: expect correct result.
    """
    in_axes = -1
    x1 = Tensor(np.array([[[3.0, 5.0, 7.0]]]).astype(np.float32))
    x2 = Tensor(np.array([[[4.0, 12.0, 24.0]]]).astype(np.float32))
    nest_vmap = ops.vmap(ops.vmap(
        hypot_forward_func, in_axes=in_axes, out_axes=0), in_axes=in_axes, out_axes=0)
    out = nest_vmap(x1, x2)
    print("out:", out)
