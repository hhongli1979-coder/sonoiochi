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
from mindspore import ops, Tensor
import test_utils


@test_utils.run_with_cell
def fill_forward_func(shape, value):
    return ops.auto_generate.fill_(shape, value)


@test_utils.run_with_cell
def fill_backward_func(shape, value):
    return ops.grad(fill_forward_func, (0,))(shape, value)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_fill_forward(mode):
    """
    Feature: Ops.
    Description: test op fill.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    shape = Tensor(np.array([2, 4]), ms.int64)
    value = Tensor(128., ms.float32)
    out = fill_forward_func(shape, value)
    expect = [[128., 128., 128., 128.], [128., 128., 128., 128.]]
    assert np.allclose(out.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_fill_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op fill.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    shape = ms.Tensor(np.array([3, 4, 5]), ms.int64)
    value = 128.
    grads = fill_backward_func(shape, value)
    expect = [0., 0., 0.]
    assert np.allclose(grads.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_fill_vmap(mode):
    """
    Feature: test vmap function.
    Description: test fill op vmap.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    shape = Tensor(np.array([2, 3]), ms.int64)
    value = Tensor([[21., 22.], [23., 24.]], ms.float32)
    nest_vmap = ops.vmap(ops.vmap(fill_forward_func, in_axes=(None, 0)), in_axes=(None, 0))
    output = nest_vmap(shape, value)
    expect = [[[[21., 21., 21.], [21., 21., 21.]], [[22., 22., 22.], [22., 22., 22.]]],
              [[[23., 23., 23.], [23., 23., 23.]], [[24., 24., 24.], [24., 24., 24.]]]]
    assert np.allclose(output.asnumpy(), expect)

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_fill_dynamic_shape(mode):
    """
    Feature: Ops dynamic shape.
    Description: test op fill with dynamic shape input.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    shape = Tensor(np.array([2, 4]), ms.int64)
    value = Tensor(128., ms.float32)
    out = fill_forward_func(shape, value)
    expect = [[128., 128., 128., 128.], [128., 128., 128., 128.]]
    assert np.allclose(out.asnumpy(), expect)

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_fill_dynamic_rank(mode):
    """
    Feature: Ops dynamic shape.
    Description: test op fill with dynamic shape input.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    shape = Tensor(np.array([2, 4]), ms.int64)
    value = Tensor(128., ms.float32)
    out = fill_forward_func(shape, value)
    expect = [[128., 128., 128., 128.], [128., 128., 128., 128.]]
    assert np.allclose(out.asnumpy(), expect)
