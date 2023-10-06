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
def igammac_forward_func(a, x):
    return ops.auto_generate.igammac(a, x)


@ms.jit
def igammac_backward_func(a, x):
    return ops.grad(igammac_forward_func, (0,))(a, x)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
def test_igammac_forward():
    """
    Feature: Ops.
    Description: test op igammac.
    Expectation: expect correct result.
    """
    a = ms.Tensor(np.array([2.0, 4.0, 6.0, 8.0]).astype(np.float32))
    x = ms.Tensor(np.array([2.0, 3.0, 4.0, 5.0]).astype(np.float32))
    expect_out = np.array([0.40600586, 0.6472318, 0.7851304, 0.8666283])
    out = igammac_forward_func(a, x)
    print("out:", out)
    assert np.allclose(out.asnumpy(), expect_out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
def test_igammac_backward():
    """
    Feature: Auto grad.
    Description: test auto grad of op igammac.
    Expectation: expect correct result.
    """
    a = ms.Tensor(np.array([2.0, 4.0, 6.0, 8.0]).astype(np.float32))
    x = ms.Tensor(np.array([2.0, 3.0, 4.0, 5.0]).astype(np.float32))
    grads = igammac_backward_func(a, x)
    print("grads:", grads)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
def test_igammac_vmap():
    """
    Feature: test vmap function.
    Description: test igammac op vmap.
    Expectation: expect correct result.
    """
    in_axes = -1
    a = ms.Tensor(
        np.array([[[2.0, 4.0, 6.0, 8.0], [2.0, 4.0, 6.0, 8.0]]]).astype(np.float32))
    x = ms.Tensor(
        np.array([[[2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0]]]).astype(np.float32))
    nest_vmap = ops.vmap(ops.vmap(
        igammac_forward_func, in_axes=in_axes, out_axes=0), in_axes=in_axes, out_axes=0)
    out = nest_vmap(a, x)
    print("out:", out)
