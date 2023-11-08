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
def gcd_forward_func(x1, x2):
    return ops.auto_generate.gcd(x1, x2)


@test_utils.run_with_cell
def gcd_backward_func(x1, x2):
    return ops.grad(gcd_forward_func, (0,))(x1, x2)


@test_utils.run_with_cell
def gcd_dyn_shape_func(x1, x2):
    return ops.auto_generate.gcd(x1, x2)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_func
def test_gcd_forward(mode):
    """
    Feature: Ops.
    Description: test op gcd.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x1 = ms.Tensor(np.array([7, 8, 9]), ms.int32)
    x2 = ms.Tensor(np.array([14, 6, 12]), ms.int32)
    expect_out = np.array([7, 2, 3])
    out = gcd_forward_func(x1, x2)
    print("out:", out)
    assert np.allclose(out.asnumpy(), expect_out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_func
def test_gcd_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op gcd when Primitive Gcd's bprop not defined.
    Expectation: expect it raises RuntimeError.
    """
    ms.context.set_context(mode=mode)
    x1 = ms.Tensor(np.array([7, 8, 9]), ms.int32)
    x2 = ms.Tensor(np.array([14, 6, 12]), ms.int32)
    with pytest.raises(RuntimeError):
        gcd_backward_func(x1, x2)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_func
def test_gcd_vmap(mode):
    """
    Feature: test vmap function.
    Description: test gcd op vmap.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    in_axes = -1
    x1 = ms.Tensor(np.array([7, 8, 9]), ms.int32)
    x2 = ms.Tensor(np.array([14, 6, 12]), ms.int32)
    nest_vmap = ops.vmap(gcd_forward_func, in_axes=in_axes, out_axes=0)
    out = nest_vmap(x1, x2)
    print("out:", out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_gcd_dynamic(mode):
    """
    Feature: test dynamic tensor and dynamic scalar of gcd.
    Description: test dynamic tensor and dynamic scalar of gcd.
    Expectation: expect correct result.
    """

    ms.context.set_context(mode=mode)
    x1_dyn = ms.Tensor(shape=[None, None], dtype=ms.int32)
    x2_dyn = ms.Tensor(shape=[None, None], dtype=ms.int32)
    test_cell = test_utils.to_cell_obj(gcd_dyn_shape_func)
    test_cell.set_inputs(x1_dyn, x2_dyn)
    x1 = ms.Tensor(np.array([[7, 8, 9]]), ms.int32)
    x2 = ms.Tensor(np.array([[14, 6, 12]]), ms.int32)
    output = test_cell(x1, x2)
    expect = np.array([[7, 2, 3]]).astype('int32')
    assert np.allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)
    x1 = ms.Tensor(np.array([[7, 8, 9], [1, 2, 3]]), ms.int32)
    x2 = ms.Tensor(np.array([[14, 6, 12], [4, 5, 6]]), ms.int32)
    output1 = test_cell(x1)
    expect1 = np.array([[7, 2, 3], [1, 1, 3]]).astype('int32')
    assert np.allclose(output1.asnumpy(), expect1, rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_gcd_dynamic_rank(mode):
    """
    Feature: test dynamic rank tensor of gcd.
    Description: test dynamic rank tensor of gcd.
    Expectation: expect correct result.
    """

    ms.context.set_context(mode=mode)
    x1_dyn = ms.Tensor(shape=None, dtype=ms.int32)
    x2_dyn = ms.Tensor(shape=None, dtype=ms.int32)
    test_cell = test_utils.to_cell_obj(gcd_dyn_shape_func)
    test_cell.set_inputs(x1_dyn, x2_dyn)
    x1 = ms.Tensor(np.array([[7, 8, 9]]), ms.int32)
    x2 = ms.Tensor(np.array([[14, 6, 12]]), ms.int32)
    output = test_cell(x1, x2)
    expect = np.array([[7, 2, 3]]).astype('int32')
    assert np.allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)
    x11 = ms.Tensor(np.array([[7, 8, 9], [1, 2, 3]]), ms.int32)
    x22 = ms.Tensor(np.array([[14, 6, 12], [4, 5, 6]]), ms.int32)
    output1 = test_cell(x11, x22)
    expect1 = np.array([[7, 2, 3], [1, 1, 3]]).astype('int32')
    assert np.allclose(output1.asnumpy(), expect1, rtol=1e-4, atol=1e-4)
