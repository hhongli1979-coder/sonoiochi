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
def heaviside_forward_func(x, value):
    return ops.auto_generate.heaviside(x, value)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
def test_heaviside_forward():
    """
    Feature: Ops.
    Description: test op heaviside.
    Expectation: expect correct result.
    """
    x = Tensor(np.array([-1.5, 0.0, 2.0]).astype(np.float32))
    value = Tensor(np.array([0.5]).astype(np.float32))
    out = heaviside_forward_func(x, value)
    print("out:", out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
def test_heaviside_vmap():
    """
    Feature: test vmap function.
    Description: test heaviside op vmap.
    Expectation: expect correct result.
    """
    in_axes = 0
    value = Tensor(np.array([[[0.5]]]).astype(np.float32))
    x = Tensor(np.array([[[-1.5, 0.0, 2.0]]]).astype(np.float32))
    nest_vmap = ops.vmap(ops.vmap(
        heaviside_forward_func, in_axes=in_axes), in_axes=in_axes)
    out = nest_vmap(x, value)
    print("out:", out)
