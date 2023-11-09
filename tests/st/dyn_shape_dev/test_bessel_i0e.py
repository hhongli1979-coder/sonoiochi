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
def bessel_i0e_forward_func(x):
    return ops.auto_generate.bessel_i0e(x)


@test_utils.run_with_cell
def bessel_i0e_backward_func(x):
    return ops.grad(bessel_i0e_forward_func, (0,))(x)


def bessel_i0e_dyn_shape_func(x):
    return ops.auto_generate.bessel_i0e(x)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode',
                         [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_bessel_i0e_forward(mode):
    """
    Feature: Ops.
    Description: test op bessel_i0e.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.array([0.24, 0.83, 0.31, 0.09]), ms.float32)
    out = bessel_i0e_forward_func(x)
    expect = np.array([0.7979961, 0.5144438, 0.75117415, 0.9157829],
                      dtype=np.float32)
    assert np.allclose(out.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode',
                         [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_bessel_i0e_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op bessel_i0e.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.array([1., 2., 3.]), ms.float32)
    grad_x = bessel_i0e_backward_func(x)
    expect_grad_x = np.array([-2.57849187e-01, -9.32390392e-02, -4.61736768e-02],
                             np.float32)
    assert np.allclose(grad_x.asnumpy(), expect_grad_x)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode',
                         [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_bessel_i0e_vmap(mode):
    """
    Feature: test vmap function.
    Description: test bessel_i0e op vmap.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.array([0.24, 0.83, 0.31, 0.09]), ms.float32)
    bessel_i0e_vmap = ops.vmap(bessel_i0e_forward_func)
    out = bessel_i0e_vmap(x)
    expect = np.array([0.7979961, 0.5144438, 0.75117415, 0.9157829],
                      dtype=np.float32)
    assert np.allclose(out.asnumpy(), expect, rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode',
                         [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_bessel_i0e_dynamic_shape(mode):
    """
    Feature: test dynamic tensor of bessel_i0e.
    Description: test dynamic tensor of bessel_i0e.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x_dyn = ms.Tensor(shape=[None, 4], dtype=ms.float32)
    x = ms.Tensor(
        np.array([[0.24, 0.83, 0.31, 0.09],
                  [0.24, 0.83, 0.31, 0.09]]),
        ms.float32)
    test_cell = test_utils.to_cell_obj(bessel_i0e_dyn_shape_func)
    test_cell.set_inputs(x_dyn)
    out = test_cell(x)
    expect = np.array([[0.7979961, 0.5144438, 0.75117415, 0.9157829],
                       [0.7979961, 0.5144438, 0.75117415, 0.9157829]],
                      dtype=np.float32)
    assert np.allclose(out.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    x_2 = ms.Tensor(
        np.array([[0.24, 0.83, 0.31, 0.09],
                  [0.24, 0.83, 0.31, 0.09],
                  [0.24, 0.83, 0.31, 0.09]]),
        ms.float32)
    out_2 = test_cell(x_2)
    expect_2 = np.array([[0.7979961, 0.5144438, 0.75117415, 0.9157829],
                         [0.7979961, 0.5144438, 0.75117415, 0.9157829],
                         [0.7979961, 0.5144438, 0.75117415, 0.9157829]],
                        dtype=np.float32)
    assert np.allclose(out_2.asnumpy(), expect_2, rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode',
                         [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_bessel_i0e_dynamic_rank(mode):
    """
    Feature: test dynamic tensor of bessel_i0e.
    Description: test dynamic tensor of bessel_i0e.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    x = ms.Tensor(
        np.array([[0.24, 0.83, 0.31, 0.09],
                  [0.24, 0.83, 0.31, 0.09]]),
        ms.float32)
    test_cell = test_utils.to_cell_obj(bessel_i0e_dyn_shape_func)
    test_cell.set_inputs(x_dyn)
    out = test_cell(x)
    expect = np.array([[0.7979961, 0.5144438, 0.75117415, 0.9157829],
                       [0.7979961, 0.5144438, 0.75117415, 0.9157829]],
                      dtype=np.float32)
    assert np.allclose(out.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    x_2 = ms.Tensor(
        np.array([[0.24, 0.83, 0.31, 0.09],
                  [0.24, 0.83, 0.31, 0.09],
                  [0.24, 0.83, 0.31, 0.09]]),
        ms.float32)
    out_2 = test_cell(x_2)
    expect_2 = np.array([[0.7979961, 0.5144438, 0.75117415, 0.9157829],
                         [0.7979961, 0.5144438, 0.75117415, 0.9157829],
                         [0.7979961, 0.5144438, 0.75117415, 0.9157829]],
                        dtype=np.float32)
    assert np.allclose(out_2.asnumpy(), expect_2, rtol=1e-4, atol=1e-4)
