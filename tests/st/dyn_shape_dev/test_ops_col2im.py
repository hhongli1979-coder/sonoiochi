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

np.random.seed(1)
ms.context.set_context(ascend_config={"precision_mode": "force_fp32"})


@test_utils.run_with_cell
def col2im_forward_func(x, output_size):
    return ops.auto_generate.col2im(x, output_size, kernel_size=[2, 2], dilation=[2, 2], \
        padding=[2, 2], stride=[2, 2])


@test_utils.run_with_cell
def col2im_backward_func(x, output_size):
    return ops.grad(col2im_forward_func, (0,))(x, output_size)


def col2im_dyn_shape_func(x, output_size):
    return ops.auto_generate.col2im(x, output_size, kernel_size=[2, 2], dilation=[2, 2], \
        padding=[2, 2], stride=[2, 2])


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_func
def test_col2im_forward(mode):
    """
    Feature: Ops.
    Description: test op col2im.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.random.rand(16, 16, 4, 25).astype(np.float32))
    output_size = ms.Tensor([8, 8], dtype=ms.int32)
    output = col2im_forward_func(x, output_size)
    expect = (16, 16, 8, 8)
    assert output.shape == expect


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_func
def test_col2im_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op col2im.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.random.rand(16, 16, 4, 25).astype(np.float32))
    output_size = ms.Tensor([8, 8], dtype=ms.int32)
    grads = col2im_backward_func(x, output_size)
    print(grads)
    expect_shape = (16, 16, 4, 25)
    assert np.allclose(grads.shape, expect_shape)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.PYNATIVE_MODE, ms.context.GRAPH_MODE])
@test_utils.run_test_func
def test_col2im_dynamic(mode):
    """
    Feature: test dynamic tensor of col2im.
    Description: test dynamic tensor of col2im.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x_dyn = ms.Tensor(shape=[None, None, None, None], dtype=ms.float32)
    output_size_dyn = ms.Tensor(shape=[None], dtype=ms.int32)
    test_cell = test_utils.to_cell_obj(col2im_dyn_shape_func)
    test_cell.set_inputs(x_dyn, output_size_dyn)
    np_x = ms.Tensor(np.random.rand(16, 16, 4, 25).astype(np.float32))
    x = ms.Tensor(np_x, ms.float32)
    output_size = ms.Tensor([8, 8], dtype=ms.int32)
    output = test_cell(x, output_size)
    expect_shape = (16, 16, 8, 8)
    assert np.allclose(output.shape, expect_shape)
    np_x1 = ms.Tensor(np.random.rand(8, 8, 4, 9).astype(np.float32))
    x1 = ms.Tensor(np_x1, ms.float32)
    output_size1 = ms.Tensor([4, 4], dtype=ms.int32)
    output1 = test_cell(x1, output_size1)
    expect_shape1 = (8, 8, 4, 4)
    assert np.allclose(output1.shape, expect_shape1)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.PYNATIVE_MODE, ms.context.GRAPH_MODE])
@test_utils.run_test_func
def test_col2im_dynamic_rank(mode):
    """
    Feature: test dynamic rank tensor of col2im.
    Description: test dynamic rank tensor of col2im.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    output_size_dyn = ms.Tensor(shape=None, dtype=ms.int32)
    test_cell = test_utils.to_cell_obj(col2im_dyn_shape_func)
    test_cell.set_inputs(x_dyn, output_size_dyn)
    np_x = ms.Tensor(np.random.rand(16, 16, 4, 25).astype(np.float32))
    x = ms.Tensor(np_x, ms.float32)
    output_size = ms.Tensor([8, 8], dtype=ms.int32)
    output = test_cell(x, output_size)
    expect_shape = (16, 16, 8, 8)
    assert np.allclose(output.shape, expect_shape)
    np_x1 = ms.Tensor(np.random.rand(8, 8, 4, 9).astype(np.float32))
    x1 = ms.Tensor(np_x1, ms.float32)
    output_size1 = ms.Tensor([4, 4], dtype=ms.int32)
    output1 = test_cell(x1, output_size1)
    expect_shape1 = (8, 8, 4, 4)
    assert np.allclose(output1.shape, expect_shape1)
