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
def gather_nd_forward_func(input_x, indices):
    return ops.auto_generate.gather_nd(input_x, indices)


@test_utils.run_with_cell
def gather_nd_backward_func(input_x, indices):
    return ops.grad(gather_nd_forward_func, (0,))(input_x, indices)


def gather_nd_dyn_func(input_x, indices):
    return ops.auto_generate.gather_nd(input_x, indices)


def gather_nd_backward_dyn_func(input_x, indices):
    return ops.grad(gather_nd_forward_func, (0,))(input_x, indices)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_gather_nd_forward(mode):
    """
    Feature: Ops.
    Description: test op gather_nd.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    input_x = Tensor(np.array([[-0.1, 0.3, 3.6], [0.4, 0.5, -3.2]]), ms.float32)
    indices = Tensor(np.array([[0, 0], [1, 1]]), ms.int32)
    output = gather_nd_forward_func(input_x, indices)
    mutable_output = gather_nd_forward_func(ms.mutable(input_x), ms.mutable(indices))
    expect = [-0.1, 0.5]
    assert np.allclose(output.asnumpy(), expect, rtol=0.001)
    assert np.allclose(mutable_output.asnumpy(), expect, rtol=0.001)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_gather_nd_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op gather_nd.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    input_x = Tensor(np.array([[-0.1, 0.3, 3.6], [0.4, 0.5, -3.2]]), ms.float32)
    indices = Tensor(np.array([[0, 0], [1, 1]]), ms.int32)
    output = gather_nd_backward_func(input_x, indices)
    mutable_output = gather_nd_backward_func(ms.mutable(input_x), ms.mutable(indices))
    expect = [[1., 0., 0.], [0., 1., 0.]]
    assert np.allclose(output.asnumpy(), expect, rtol=0.001)
    assert np.allclose(mutable_output.asnumpy(), expect, rtol=0.001)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_gather_nd_vmap(mode):
    """
    Feature: test vmap function.
    Description: test gather_nd op vmap.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    input_x = Tensor(np.array([[[[-0.1, 0.3, 3.6], [0.4, 0.5, -3.2]]]]), ms.float32)
    indices = Tensor(np.array([[[[0, 0], [1, 1]]]]), ms.int32)
    nest_vmap = ops.vmap(ops.vmap(gather_nd_forward_func, in_axes=0), in_axes=0)
    output = nest_vmap(input_x, indices)
    expect = [[[-0.1, 0.5]]]
    assert np.allclose(output.asnumpy(), expect, rtol=0.001)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_gather_nd_dynamic_shape(mode):
    """
    Feature: test dynamic shape.
    Description: test gather_nd op dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x1 = Tensor(np.array([[-0.1, 0.3, 3.6], [0.4, 0.5, -3.2]]), ms.float32)
    indices1 = Tensor(np.array([[0, 0], [1, 1]]), ms.int32)
    expect_out1 = np.array([-0.1, 0.5], dtype=np.float32)
    x_dyn1 = ms.Tensor(shape=[None, None], dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(gather_nd_dyn_func)
    test_cell.set_inputs(x_dyn1, indices1)
    out1 = test_cell(x1, indices1)
    assert np.allclose(out1.numpy(), expect_out1)

    x2 = Tensor(np.array([[-0.2, 0.4], [0.6, 0.8]]), ms.float32)
    indices2 = Tensor(np.array([[0, 1], [1, 0]]), ms.int32)
    expect_out2 = np.array([0.4, 0.6], dtype=np.float32)
    x_dyn2 = ms.Tensor(shape=[None, None], dtype=ms.float32)
    test_cell.set_inputs(x_dyn2, indices2)
    out2 = test_cell(x2, indices2)
    assert np.allclose(out2.numpy(), expect_out2)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_gather_nd_dynamic_rank(mode):
    """
    Feature: test dynamic rank.
    Description: test gather_nd op dynamic rank.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x1 = Tensor(np.array([[-0.1, 0.3, 3.6], [0.4, 0.5, -3.2]]), ms.float32)
    indices1 = Tensor(np.array([[0, 0], [1, 1]]), ms.int32)
    expect_out1 = np.array([-0.1, 0.5], dtype=np.float32)
    x_dyn1 = ms.Tensor(shape=None, dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(gather_nd_dyn_func)
    test_cell.set_inputs(x_dyn1, indices1)
    out1 = test_cell(x1, indices1)
    assert np.allclose(out1.numpy(), expect_out1)

    x2 = Tensor(np.array([-0.2, 0.4, 0.6, 0.8]), ms.float32)
    indices2 = Tensor(np.array([[0], [1], [1], [0]]), ms.int32)
    expect_out2 = np.array([-0.2, 0.4, 0.4, -0.2], dtype=np.float32)
    x_dyn2 = ms.Tensor(shape=None, dtype=ms.float32)
    test_cell.set_inputs(x_dyn2, indices2)
    out2 = test_cell(x2, indices2)
    assert np.allclose(out2.numpy(), expect_out2)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_gather_nd_backward_dynamic_shape(mode):
    """
    Feature: test dynamic shape.
    Description: test gather_nd backward op dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x1 = Tensor(np.array([[-0.1, 0.3, 3.6], [0.4, 0.5, -3.2]]), ms.float32)
    indices1 = Tensor(np.array([[0, 0], [1, 1]]), ms.int32)
    expect_out1 = np.array([[1., 0., 0.], [0., 1., 0.]], dtype=np.float32)
    x_dyn1 = ms.Tensor(shape=[None, None], dtype=ms.float32)
    indices_dyn1 = ms.Tensor(shape=[None, None], dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(gather_nd_backward_dyn_func)
    test_cell.set_inputs(x_dyn1, indices_dyn1)
    out1 = test_cell(x1, indices1)
    assert np.allclose(out1.numpy(), expect_out1)

    x2 = Tensor(np.array([[-0.2, 0.4], [0.6, 0.8]]), ms.float32)
    indices2 = Tensor(np.array([[0, 1], [1, 0], [1, 1]]), ms.int32)
    expect_out2 = np.array([0.4, 0.6], dtype=np.float32)
    x_dyn2 = ms.Tensor(shape=[None, None], dtype=ms.float32)
    indices_dyn2 = ms.Tensor(shape=[None, None], dtype=ms.float32)
    test_cell.set_inputs(x_dyn2, indices_dyn2)
    out2 = test_cell(x2, indices2)
    assert np.allclose(out2.numpy(), expect_out2)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_gather_nd_backward_dynamic_rank(mode):
    """
    Feature: test dynamic rank.
    Description: test gather_nd backward op dynamic rank.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x1 = Tensor(np.array([[-0.1, 0.3, 3.6], [0.4, 0.5, -3.2]]), ms.float32)
    indices1 = Tensor(np.array([[0, 0], [1, 1]]), ms.int32)
    expect_out1 = np.array([[1., 0., 0.], [0., 1., 0.]], dtype=np.float32)
    x_dyn1 = ms.Tensor(shape=None, dtype=ms.float32)
    indices_dyn1 = ms.Tensor(shape=None, dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(gather_nd_backward_dyn_func)
    test_cell.set_inputs(x_dyn1, indices_dyn1)
    out1 = test_cell(x1, indices1)
    assert np.allclose(out1.numpy(), expect_out1)

    x2 = Tensor(np.array([-0.2, 0.4, 0.6, 0.8]), ms.float32)
    indices2 = Tensor(np.array([[0], [1], [1], [0]]), ms.int32)
    expect_out2 = np.array([-0.2, 0.4, 0.4, -0.2], dtype=np.float32)
    x_dyn2 = ms.Tensor(shape=None, dtype=ms.float32)
    indices_dyn2 = ms.Tensor(shape=None, dtype=ms.float32)
    test_cell.set_inputs(x_dyn2, indices_dyn2)
    out2 = test_cell(x2, indices2)
    assert np.allclose(out2.numpy(), expect_out2)
