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
def list_equal_forward_func(x, y):
    return ops.auto_generate.list_equal(x, y)


@test_utils.run_with_cell
def list_equal_backward_func(x, y):
    return ops.grad(list_equal_forward_func, (0,))(x, y)


@test_utils.run_with_cell
def list_greater_equal_forward_func(x, y):
    return ops.auto_generate.list_greater_equal(x, y)


@test_utils.run_with_cell
def list_greater_equal_backward_func(x, y):
    return ops.grad(list_greater_equal_forward_func, (0,))(x, y)


@test_utils.run_with_cell
def list_greater_than_forward_func(x, y):
    return ops.auto_generate.list_greater_than(x, y)


@test_utils.run_with_cell
def list_greater_than_backward_func(x, y):
    return ops.grad(list_greater_equal_forward_func, (0,))(x, y)


@test_utils.run_with_cell
def list_less_equal_forward_func(x, y):
    return ops.auto_generate.list_less_equal(x, y)


@test_utils.run_with_cell
def list_less_equal_backward_func(x, y):
    return ops.grad(list_less_equal_forward_func, (0,))(x, y)


@test_utils.run_with_cell
def list_less_than_forward_func(x, y):
    return ops.auto_generate.list_less_than(x, y)


@test_utils.run_with_cell
def list_less_than_backward_func(x, y):
    return ops.grad(list_less_than_forward_func, (0,))(x, y)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE])
def test_list_comp_forward(mode):
    """
    Feature: Ops.
    Description: test op list comparison.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = [1, 2, 4]
    y = [1, 2, 3]
    output = list_equal_forward_func(x, y)
    assert np.allclose(output, x == y)
    output = list_greater_equal_forward_func(x, y)
    assert np.allclose(output, x >= y)
    output = list_greater_than_forward_func(x, y)
    assert np.allclose(output, x > y)
    output = list_less_equal_forward_func(x, y)
    assert np.allclose(output, x <= y)
    output = list_less_than_forward_func(x, y)
    assert np.allclose(output, x < y)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE])
def test_list_comp_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op list comparison.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = [1, 2, 3]
    y = [1, 2, 4]
    grads = list_equal_backward_func(x, y)
    assert not grads
    grads = list_greater_equal_backward_func(x, y)
    assert not grads
    grads = list_greater_than_backward_func(x, y)
    assert not grads
    grads = list_less_equal_backward_func(x, y)
    assert not grads
    grads = list_less_than_backward_func(x, y)
    assert not grads
