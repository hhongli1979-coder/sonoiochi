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
from mindspore import Tensor
import mindspore as ms
import tensorflow as tf


@test_utils.run_with_cell
def cumulative_logsumexp_forward_func(x, axis, exclusive, reverse):
    return ops.auto_generate.cumulative_logsumexp(x, axis, exclusive, reverse)


@test_utils.run_with_cell
def cumulative_logsumexp_backward_func(x, axis, exclusive, reverse):
    return ops.grad(cumulative_logsumexp_forward_func, (0,))(x, axis, exclusive, reverse)


@test_utils.run_with_cell
def cumulative_logsumexp_dyn_shape_func(x, axis, exclusive, reverse):
    return ops.auto_generate.cumulative_logsumexp(x, axis, exclusive, reverse)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cumulative_logsumexp_forward(context_mode, dtype):
    """
    Feature: Ops.
    Description: test op cumulative_logsumexp.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    np_array = np.random.rand(2, 4, 3, 5).astype(dtype)
    x_ms = Tensor(np_array)
    x_tf = tf.constant(np_array)
    axis = 1
    exclusive = False
    reverse = False
    out = cumulative_logsumexp_forward_func(x_ms, axis, exclusive, reverse)
    expect = tf.math.cumulative_logsumexp(x_tf, axis, exclusive=exclusive, reverse=reverse)
    assert np.allclose(out.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.PYNATIVE_MODE]) # 图模式报错说没有这个算子
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cumulative_logsumexp_backward(context_mode, dtype):
    """
    Feature: Auto grad.
    Description: test auto grad of op cumulative_logsumexp.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    np_array = np.array([[1, 2, 3, 4], [5, 6, 7, 8]]).astype(dtype)
    x = Tensor(np_array)
    axis = 1
    exclusive = False
    reverse = False
    out = cumulative_logsumexp_backward_func(x, axis, exclusive, reverse)
    print(out.asnumpy())
    expect = np.array([[1.39103079e+00, 1.06293142e+00, 9.02123809e-01, 6.43914163e-01],
                       [1.39103031e+00, 1.06293130e+00, 9.02123809e-01, 6.43914521e-01]]).astype(dtype)
    assert np.allclose(out.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_cumulative_logsumexp_dynamic(context_mode):
    """
    Feature: test dynamic shape feature of cumulative_logsumexp.
    Description: test dynamic shape feature of cumulative_logsumexp.
    Expectation: expect correct result.
    """

    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
    axis = 1
    exclusive = False
    reverse = False
    test_cell = test_utils.to_cell_obj(cumulative_logsumexp_dyn_shape_func)
    test_cell.set_inputs(x_dyn, axis, exclusive, reverse)

    x1 = ms.Tensor(np.array([[1, 2, 3, 4], [5, 6, 7, 8]]), ms.float32)
    out1 = test_cell(x1, axis, exclusive, reverse)
    expect1 = cumulative_logsumexp_forward_func(x1, axis, exclusive, reverse)
    assert np.allclose(out1.asnumpy(), expect1.asnumpy(), rtol=1e-4, atol=1e-4)

    x2 = ms.Tensor(np.array([[2, 3, 4], [6, 7, 8]]), ms.float32)
    out2 = test_cell(x2, axis, exclusive, reverse)
    expect2 = cumulative_logsumexp_forward_func(x2, axis, exclusive, reverse)
    assert np.allclose(out2.asnumpy(), expect2.asnumpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_cumulative_logsumexp_dynamic_rank(context_mode):
    """
    Feature: test dynamic rank feature of cumulative_logsumexp.
    Description: test dynamic rank feature of cumulative_logsumexp.
    Expectation: expect correct result.
    """

    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    axis = 1
    exclusive = False
    reverse = False
    test_cell = test_utils.to_cell_obj(cumulative_logsumexp_dyn_shape_func)
    test_cell.set_inputs(x_dyn, axis, exclusive, reverse)

    x1 = ms.Tensor(np.array([[1, 2, 3, 4], [5, 6, 7, 8]]), ms.float32)
    out1 = test_cell(x1, axis, exclusive, reverse)
    expect1 = cumulative_logsumexp_forward_func(x1, axis, exclusive, reverse)
    assert np.allclose(out1.asnumpy(), expect1.asnumpy(), rtol=1e-4, atol=1e-4)

    x2 = ms.Tensor(np.array([[[2, 3, 4], [6, 7, 8]]]), ms.float32)
    out2 = test_cell(x2, axis, exclusive, reverse)
    expect2 = cumulative_logsumexp_forward_func(x2, axis, exclusive, reverse)
    assert np.allclose(out2.asnumpy(), expect2.asnumpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.PYNATIVE_MODE]) # 图模式报错说没有这个算子
def test_cumulative_logsumexp_backward_dynamic(context_mode):
    """
    Feature: test barkward dynamic rank feature of cumulative_logsumexp.
    Description: test barkward dynamic rank feature of cumulative_logsumexp.
    Expectation: expect correct result.
    """

    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
    axis = 1
    exclusive = False
    reverse = False
    test_cell = test_utils.to_cell_obj(cumulative_logsumexp_backward_func)
    test_cell.set_inputs(x_dyn, axis, exclusive, reverse)

    x1 = ms.Tensor(np.array([[1, 2, 3, 4], [5, 6, 7, 8]]), ms.float32)
    out1 = test_cell(x1, axis, exclusive, reverse)
    expect = np.array([[1.39103079e+00, 1.06293142e+00, 9.02123809e-01, 6.43914163e-01],
                       [1.39103031e+00, 1.06293130e+00, 9.02123809e-01, 6.43914521e-01]]).astype('float32')
    assert np.allclose(out1.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    x2 = ms.Tensor(np.array([[2, 3, 4], [6, 7, 8]]), ms.float32)
    out2 = test_cell(x2, axis, exclusive, reverse)
    expect = np.array([[1.35897076e+00, 9.75786865e-01, 6.65240347e-01],
                       [1.35897052e+00, 9.75787103e-01, 6.65240347e-01]]).astype('float32')
    assert np.allclose(out2.asnumpy(), expect, rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.PYNATIVE_MODE]) # 图模式报错说没有这个算子
def test_cumulative_logsumexp_backward_dynamic_rank(context_mode):
    """
    Feature: test barkward dynamic rank feature of cumulative_logsumexp.
    Description: test barkward dynamic rank feature of cumulative_logsumexp.
    Expectation: expect correct result.
    """

    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    axis = 1
    exclusive = False
    reverse = True
    test_cell = test_utils.to_cell_obj(cumulative_logsumexp_backward_func)
    test_cell.set_inputs(x_dyn, axis, exclusive, reverse)

    x1 = ms.Tensor(np.array([[11, 1, -4, 4], [2, 16, 7, -3]]), ms.float32)
    out1 = test_cell(x1, axis, exclusive, reverse)
    expect = np.array([[9.99042988e-01, 4.74560037e-02, 6.55105046e-04, 2.95284271e+00],
                       [ 8.31422653e-07,  1.99975145e+00, 1.00020170e+00, 1.00004530e+00]]).astype('float32')
    assert np.allclose(out1.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    x2 = ms.Tensor(np.array([[[2, -0.4, 4], [6, 7, -1]]]), ms.float32)
    out2 = test_cell(x2, axis, exclusive, reverse)
    expect = np.array([[[1.79862119e-02, 6.10879157e-04, 9.93307173e-01],
                        [1.98201394e+00, 1.99938881e+00, 1.00669277e+00]]]).astype('float32')
    assert np.allclose(out2.asnumpy(), expect, rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cumulative_logsumexp_vmap(context_mode, dtype):
    """
    Feature: Vmap.
    Description: test vmap of op cumulative_logsumexp.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    np_array = np.array([[[0.12, 2.34, 1.34, -1.45], [-2, 1.6, 0.7, -2.3]]]).astype(dtype)
    x = Tensor(np_array)
    axis = -1
    exclusive = False
    reverse = True
    nest_vmap = ops.vmap(ops.vmap(cumulative_logsumexp_forward_func, in_axes=(0, None, None, None)), in_axes=(0, None, None, None))
    out = nest_vmap(x, axis, exclusive, reverse)
    expect_out = np.array([[[2.7448542, 2.6696453, 1.3996089, 1.45],
                            [1.9744115, 1.9554423, 0.7485874, 2.3]]]).astype(dtype)
    assert (out.asnumpy() == expect_out).all()






# [[ 7.24503100e-02,  1.38625252e+00,  1.45210683e+00,  1.08919024e+00],
#  [ 1.87903568e-02,  1.38855720e+00,  1.51711929e+00,  1.07553279e+00]]


