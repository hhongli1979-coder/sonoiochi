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
def sort_forward_func(x):
    return ops.auto_generate.sort(x, axis=-1, descending=False)


@test_utils.run_with_cell
def sort_backward_func(x):
    return ops.grad(sort_forward_func, (0,))(x)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_sort_forward(mode):
    """
    Feature: Ops.
    Description: test op sort.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 3, 4), ms.float32)
    out = sort_forward_func(x)
    expect_shape = (1, 3, 3, 4)
    assert out[0].asnumpy().shape == expect_shape
    assert out[1].asnumpy().shape == expect_shape
    x_1 = ms.Tensor(np.array([[8, 2, 1], [5, 9, 3], [4, 6, 7]]), ms.float32)
    out_1 = sort_forward_func(x_1)
    expect_out_y1 = np.array([[1., 2., 8.], [3., 5., 9.], [4., 6., 7.]]).astype(np.float32)
    expect_out_y2 = np.array([[2, 1, 0.], [2, 0, 1], [0, 1, 2]]).astype(np.int32)
    assert np.allclose(out_1[0].asnumpy(), expect_out_y1, 1e-04, 1e-04)
    assert np.allclose(out_1[1].asnumpy(), expect_out_y2, 1e-04, 1e-04)



@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_sort_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op sort.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 3, 4), ms.float32)
    grads = sort_backward_func(x)
    print("grads:", grads[0].shape)
    expect_shape = (1, 3, 3, 4)
    assert grads[0].asnumpy().shape == expect_shape
    assert grads[1].asnumpy().shape == expect_shape
    x_1 = ms.Tensor(np.array([[8, 2, 1], [5, 9, 3], [4, 6, 7]]), ms.float32)
    out_1 = sort_backward_func(x_1)
    expect_out_y1 = np.array([[1., 2., 8.], [3., 5., 9.], [4., 6., 7.]]).astype(np.float32)
    expect_out_y2 = np.array([[2, 1, 0.], [2, 0, 1], [0, 1, 2]]).astype(np.int32)
    assert np.allclose(out_1[0].asnumpy(), expect_out_y1, 1e-04, 1e-04)
    assert np.allclose(out_1[1].asnumpy(), expect_out_y2, 1e-04, 1e-04)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_sort_op_dynamic_shape(mode):
    """
    Feature: sort ops.
    Description: test ops sort dynamic shape tensor input.
    Expectation: output the right result.
    """
    ms.context.set_context(mode=mode)
    x_dyn = ms.Tensor(shape=[None, None, None, None], dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(ops.auto_generate.sort)
    test_cell.set_inputs(x_dyn)
    x_1 = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 3, 4), ms.float32)
    out_1 = test_cell(x_1)
    expect_shape = (1, 3, 3, 4)
    assert out_1[0].asnumpy().shape == expect_shape
    assert out_1[1].asnumpy().shape == expect_shape
    x_2 = ms.Tensor(np.arange(2 * 2 * 5 * 3).reshape(2, 2, 5, 3), ms.float32)
    out_2 = test_cell(x_2)
    expect_shape = (2, 2, 5, 3)
    assert out_2[0].asnumpy().shape == expect_shape
    assert out_2[1].asnumpy().shape == expect_shape


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
# @pytest.mark.platform_arm_ascend_training 动态rank ge存在缺陷
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_sort_op_dynamic_rank(mode):
    """
    Feature: sort ops.
    Description: test ops sort dynamic rank tensor input.
    Expectation: output the right result.
    """
    ms.context.set_context(mode=mode)
    x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(ops.auto_generate.sort)
    test_cell.set_inputs(x_dyn)
    x_1 = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 3, 4), ms.float32)
    out_1 = test_cell(x_1)
    expect_shape_1 = (1, 3, 3, 4)
    assert out_1[0].asnumpy().shape == expect_shape_1
    assert out_1[1].asnumpy().shape == expect_shape_1
    x_2 = ms.Tensor(np.arange(2 * 2 * 5 * 3 * 2).reshape(2, 2, 5, 3, 2), ms.float32)
    out_2 = test_cell(x_2)
    expect_shape_2 = (2, 2, 5, 3, 2)
    assert out_2[0].asnumpy().shape == expect_shape_2
    assert out_2[1].asnumpy().shape == expect_shape_2
