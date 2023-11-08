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
def bessel_i1_forward_func(x):
    return ops.auto_generate.bessel_i1(x)


@test_utils.run_with_cell
def bessel_i1_backward_func(x):
    return ops.grad(bessel_i1_forward_func, (0,))(x)


def bessel_i1_dyn_shape_func(x):
    return ops.auto_generate.bessel_i1(x)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.parametrize('mode',
                         [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_bessel_i1_forward(mode):
    """
    Feature: Ops.
    Description: test op bessel_i1.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.array([0.24, 0.83, 0.31, 0.09]), ms.float32)
    out = bessel_i1_forward_func(x)
    expect = np.array([0.1208661, 0.45177728, 0.1568694, 0.04504559],
                      dtype=np.float32)
    assert np.allclose(out.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.parametrize('mode',
                         [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_bessel_i1_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op bessel_i1.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.array([1., 2., 3.]), ms.float32)
    grad_x = bessel_i1_backward_func(x)
    expect_grad_x = np.array([7.00906873e-01, 1.48426676, 3.56300259],
                             np.float32)
    assert np.allclose(grad_x.asnumpy(), expect_grad_x)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.parametrize('mode',
                         [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_bessel_i1_vmap(mode):
    """
    Feature: test vmap function.
    Description: test bessel_i1 op vmap.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.array([0.24, 0.83, 0.31, 0.09]), ms.float32)
    bessel_i1_vmap = ops.vmap(bessel_i1_forward_func)
    out = bessel_i1_vmap(x)
    expect = np.array([0.1208661, 0.45177728, 0.1568694, 0.04504559],
                      dtype=np.float32)
    assert np.allclose(out.asnumpy(), expect, rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.parametrize('mode',
                         [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_bessel_i1_dynamic_shape(mode):
    """
    Feature: test dynamic tensor of bessel_i1.
    Description: test dynamic tensor of bessel_i1.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x_dyn = ms.Tensor(shape=[None, 4], dtype=ms.float32)
    x = ms.Tensor(
        np.array([[0.24, 0.83, 0.31, 0.09],
                  [0.24, 0.83, 0.31, 0.09]]),
        ms.float32)
    test_cell = test_utils.to_cell_obj(bessel_i1_dyn_shape_func)
    test_cell.set_inputs(x_dyn)
    out = test_cell(x)
    expect = np.array([[0.1208661, 0.45177728, 0.1568694, 0.04504559],
                       [0.1208661, 0.45177728, 0.1568694, 0.04504559]],
                      dtype=np.float32)
    assert np.allclose(out.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    x_2 = ms.Tensor(
        np.array([[0.24, 0.83, 0.31, 0.09],
                  [0.24, 0.83, 0.31, 0.09],
                  [0.24, 0.83, 0.31, 0.09]]),
        ms.float32)
    out_2 = test_cell(x_2)
    expect_2 = np.array([[0.1208661, 0.45177728, 0.1568694, 0.04504559],
                         [0.1208661, 0.45177728, 0.1568694, 0.04504559],
                         [0.1208661, 0.45177728, 0.1568694, 0.04504559]],
                        dtype=np.float32)
    assert np.allclose(out_2.asnumpy(), expect_2, rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.parametrize('mode',
                         [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_bessel_i1_dynamic_rank(mode):
    """
    Feature: test dynamic tensor of bessel_i1.
    Description: test dynamic tensor of bessel_i1.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    x = ms.Tensor(
        np.array([[0.24, 0.83, 0.31, 0.09],
                  [0.24, 0.83, 0.31, 0.09]]),
        ms.float32)
    test_cell = test_utils.to_cell_obj(bessel_i1_dyn_shape_func)
    test_cell.set_inputs(x_dyn)
    out = test_cell(x)
    expect = np.array([[0.1208661, 0.45177728, 0.1568694, 0.04504559],
                       [0.1208661, 0.45177728, 0.1568694, 0.04504559]],
                      dtype=np.float32)
    assert np.allclose(out.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    x_2 = ms.Tensor(
        np.array([[0.24, 0.83, 0.31, 0.09],
                  [0.24, 0.83, 0.31, 0.09],
                  [0.24, 0.83, 0.31, 0.09]]),
        ms.float32)
    out_2 = test_cell(x_2)
    expect_2 = np.array([[0.1208661, 0.45177728, 0.1568694, 0.04504559],
                         [0.1208661, 0.45177728, 0.1568694, 0.04504559],
                         [0.1208661, 0.45177728, 0.1568694, 0.04504559]],
                        dtype=np.float32)
    assert np.allclose(out_2.asnumpy(), expect_2, rtol=1e-4, atol=1e-4)
