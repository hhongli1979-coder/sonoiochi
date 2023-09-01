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
import pytest
import numpy as np
import mindspore as ms
from mindspore import Tensor, context
from mindspore import ops


@ms.jit
def softplus_forward_func(x):
    return ops.auto_generate.softplus(x)


@ms.jit
def softplus_backward_func(x):
    return ops.grad(softplus_forward_func, 0)(x)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_softplus_forward(mode):
    """
    Feature: Ops.
    Description: test softplus.
    Expectation: expect correct result.
    """
    x = Tensor(np.random.rand(10, 36, 12, 12).astype(data_type))
    context.set_context(mode=mode)
    out = softplus_forward_func(x)
    print(out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_softplus_backward(mode):
    x = Tensor(np.random.rand(10, 36, 12, 12).astype(data_type))
    context.set_context(mode=mode)
    grad = softplus_backward_func(x)
    print(f"grad: {grad}")


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
def test_softplus_vmap():
    """
    Feature: test vmap function.
    Description: test softplus op vmap.
    Expectation: expect correct result.
    """
    in_axes = -1
    x = ms.Tensor(np.random.randn(1, 1, 6, 6, 3, 6).astype(np.float32))
    nest_vmap = ops.vmap(ops.vmap(softplus_forward_func,
                                  in_axes=in_axes,
                                  out_axes=0),
                         in_axes=in_axes,
                         out_axes=0)
    out = nest_vmap(x)
    print("out:", out)
