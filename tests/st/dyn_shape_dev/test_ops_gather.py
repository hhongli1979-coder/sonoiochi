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
def gather_forward_func(input_params, input_indices, axis, batch_dims=0):
    return ops.auto_generate.gather(input_params, input_indices, axis, batch_dims)


@test_utils.run_with_cell
def gather_backward_func(input_params, input_indices, axis, batch_dims=0):
    return ops.grad(gather_forward_func, (0,))(input_params, input_indices, axis, batch_dims)


def gather_dyn_func(input_params, input_indices, axis, batch_dims=0):
    return ops.auto_generate.gather(input_params, input_indices, axis, batch_dims)


def gather_backward_dyn_func(input_params, input_indices, axis, batch_dims=0):
    return ops.grad(gather_forward_func, (0,))(input_params, input_indices, axis, batch_dims)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_gather_forward(mode):
    """
    Feature: Ops.
    Description: test op gather.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    input_params = Tensor(np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]), ms.float32)
    input_indices = Tensor(np.array([0, 2, 1]), ms.int32)
    axis = 1
    batch_dims = 1
    output = gather_forward_func(input_params, input_indices, axis, batch_dims)
    mutable_output = gather_forward_func(ms.mutable(input_params), ms.mutable(input_indices), ms.mutable(axis), \
                                         ms.mutable(batch_dims))
    expect = [1., 7., 10.]
    assert np.allclose(output.asnumpy(), expect)
    assert np.allclose(mutable_output.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_gather_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op gather.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    input_params = Tensor(np.array([1, 2, 3]), ms.float32)
    input_indices = Tensor(np.array([0, 2, 1]), ms.int32)
    axis = 0
    output = gather_backward_func(input_params, input_indices, axis)
    mutable_output = gather_backward_func(ms.mutable(input_params), ms.mutable(input_indices), ms.mutable(axis))
    expect = [1., 1., 1.]
    assert np.allclose(output.asnumpy(), expect)
    assert np.allclose(mutable_output.asnumpy(), expect)

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_gather_vmap(mode):
    """
    Feature: test vmap function.
    Description: test gather op vmap.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = Tensor(np.array([[1, 2, 3], [4, 5, 6]]).astype(np.float32))
    indices = Tensor(np.array([[0, 1], [1, 2]]).astype(np.int32))
    axis = 0
    nest_vmap = ops.vmap(gather_forward_func, in_axes=(0, 0, None), out_axes=0)
    output = nest_vmap(x, indices, axis)
    expect = np.array([[1, 2], [5, 6]]).astype(np.float32)
    assert np.allclose(output.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_gather_dynamic_shape(mode):
    """
    Feature: test dynamic shape.
    Description: test gather op dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x1 = Tensor(np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]), ms.float32)
    indices_1 = Tensor(np.array([0, 2, 1]), ms.int32)
    axis = 1
    batch_dims = 1
    expect_out1 = np.array([1, 7, 10], dtype=np.float32)
    x_dyn1 = ms.Tensor(shape=[None, None], dtype=ms.float32)
    indices_dyn1 = ms.Tensor(shape=[None], dtype=ms.int32)
    test_cell = test_utils.to_cell_obj(gather_dyn_func)
    test_cell.set_inputs(x_dyn1, indices_dyn1, axis, batch_dims)
    out1 = test_cell(x1, indices_1, axis, batch_dims)
    assert np.allclose(out1.numpy(), expect_out1)

    x2 = Tensor(np.array([[-0.2, 0.4, 0.5], [0.6, -0.7, 0.8]]), ms.float32)
    indices_2 = Tensor(np.array([[0, 2], [1, 1]]), ms.int32)
    batch_dims = 0
    expect_out2 = np.array([[[-0.2, 0.5], [0.4, 0.4]], [[0.6, 0.8], [-0.7, -0.7]]], dtype=np.float32)
    x_dyn2 = ms.Tensor(shape=[None, None], dtype=ms.float32)
    indices_dyn2 = ms.Tensor(shape=[None, None], dtype=ms.int32)
    test_cell.set_inputs(x_dyn2, indices_dyn2, axis, batch_dims)
    out2 = test_cell(x2, indices_2, axis, batch_dims)
    assert np.allclose(out2.numpy(), expect_out2)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_gather_dynamic_rank(mode):
    """
    Feature: test dynamic rank.
    Description: test gather op dynamic rank.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x1 = Tensor(np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]), ms.float32)
    indices_1 = Tensor(np.array([0, 2, 1]), ms.int32)
    axis = 1
    batch_dims = 1
    expect_out1 = np.array([1, 7, 10], dtype=np.float32)
    x_dyn1 = ms.Tensor(shape=None, dtype=ms.float32)
    indices_dyn1 = ms.Tensor(shape=None, dtype=ms.int32)
    test_cell = test_utils.to_cell_obj(gather_dyn_func)
    test_cell.set_inputs(x_dyn1, indices_dyn1, axis, batch_dims)
    out1 = test_cell(x1, indices_1, axis, batch_dims)
    assert np.allclose(out1.numpy(), expect_out1)

    x2 = Tensor(np.array([1, 2, 3, 4, 5, 6, 7]), ms.float32)
    indices_2 = Tensor(np.array([0, 2, 4, 2, 6]), ms.int32)
    axis = 0
    batch_dims = 0
    expect_out2 = np.array([1, 3, 5, 3, 7], dtype=np.float32)
    x_dyn2 = ms.Tensor(shape=None, dtype=ms.float32)
    indices_dyn2 = ms.Tensor(shape=None, dtype=ms.int32)
    test_cell.set_inputs(x_dyn2, indices_dyn2, axis, batch_dims)
    out2 = test_cell(x2, indices_2, axis, batch_dims)
    assert np.allclose(out2.numpy(), expect_out2)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_gather_backward_dynamic_shape(mode):
    """
    Feature: test backward dynamic shape.
    Description: test gather op backward dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x1 = Tensor(np.array([1, 2, 3]), ms.float32)
    indices_1 = Tensor(np.array([0, 2, 1]), ms.int32)
    axis = 0
    batch_dims = 0
    expect_out1 = np.array([1., 1., 1.], dtype=np.float32)
    x_dyn1 = ms.Tensor(shape=[None], dtype=ms.float32)
    indices_dyn1 = ms.Tensor(shape=[None], dtype=ms.int32)
    test_cell = test_utils.to_cell_obj(gather_backward_dyn_func)
    test_cell.set_inputs(x_dyn1, indices_dyn1, axis, batch_dims)
    out1 = test_cell(x1, indices_1, axis, batch_dims)
    assert np.allclose(out1.numpy(), expect_out1)

    x2 = Tensor(np.array([1, 2, 3, 4, 5]), ms.float32)
    indices_2 = Tensor(np.array([0, 2, 2, 1]), ms.int32)
    expect_out2 = np.array([1., 1., 1., 1], dtype=np.float32)
    x_dyn2 = ms.Tensor(shape=[None], dtype=ms.float32)
    indices_dyn2 = ms.Tensor(shape=[None], dtype=ms.int32)
    test_cell.set_inputs(x_dyn2, indices_dyn2, axis, batch_dims)
    out2 = test_cell(x2, indices_2, axis, batch_dims)
    assert np.allclose(out2.numpy(), expect_out2)

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_gather_backward_dynamic_rank(mode):
    """
    Feature: test backward dynamic rank.
    Description: test gather op backward dynamic rank.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x1 = Tensor(np.array([1, 2, 3]), ms.float32)
    indices_1 = Tensor(np.array([0, 2, 1]), ms.int32)
    axis = 0
    batch_dims = 0
    expect_out1 = np.array([1., 1., 1.], dtype=np.float32)
    x_dyn1 = ms.Tensor(shape=None, dtype=ms.float32)
    indices_dyn1 = ms.Tensor(shape=None, dtype=ms.int32)
    test_cell = test_utils.to_cell_obj(gather_backward_dyn_func)
    test_cell.set_inputs(x_dyn1, indices_dyn1, axis, batch_dims)
    out1 = test_cell(x1, indices_1, axis, batch_dims)
    assert np.allclose(out1.numpy(), expect_out1)

    x2 = Tensor(np.array([[-0.2, 0.4, 0.5], [0.6, -0.7, 0.8]]), ms.float32)
    indices_2 = Tensor(np.array([[0, 2], [1, 1]]), ms.int32)
    batch_dims = 0
    expect_out2 = np.array([[[-0.2, 0.5], [0.4, 0.4]], [[0.6, 0.8], [-0.7, -0.7]]], dtype=np.float32)
    x_dyn2 = ms.Tensor(shape=None, dtype=ms.float32)
    indices_dyn2 = ms.Tensor(shape=None, dtype=ms.int32)
    test_cell.set_inputs(x_dyn2, indices_dyn2, axis, batch_dims)
    out2 = test_cell(x2, indices_2, axis, batch_dims)
    assert np.allclose(out2.numpy(), expect_out2)