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

from functools import reduce
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops
from mindspore.ops import functional as F
import test_utils


def stack_func(x1, x2, axis):
    return F.stack((x1, x2), axis)


@test_utils.run_with_cell
def stack_forward_func(x1, x2):
    return stack_func(x1, x2, 2)


def stack_bwd_func(x1, x2, axis):
    return ops.grad(stack_func, (0, 1))(x1, x2, axis)


@test_utils.run_with_cell
def stack_backward_func(x1, x2):
    return stack_bwd_func(x1, x2, 2)


def stack_fwd_data_prepare(shape, axis=2):
    num = reduce(lambda x, y: x * y, shape)
    x1 = np.array([0] * num).reshape(shape).astype(np.float16)
    x2 = np.arange(num).reshape(shape).astype(np.float16)
    tensor_inputs = (ms.Tensor(x1), ms.Tensor(x2))
    expect = np.stack((x1, x2), axis)
    return tensor_inputs, expect


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_stack_forward(mode):
    """
    Feature: Ops.
    Description: test op stack.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    tensor_inputs, expect = stack_fwd_data_prepare((2, 2, 2, 2))
    output = stack_forward_func(tensor_inputs[0], tensor_inputs[1])
    assert np.allclose(output.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_stack_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op stack.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    test_shape = (2, 2, 2, 2)
    tensor_inputs, _ = stack_fwd_data_prepare(test_shape)
    outputs = stack_backward_func(tensor_inputs[0], tensor_inputs[1])
    expects = (np.ones(test_shape).astype(np.float16), np.ones(test_shape).astype(np.float16))
    for output, expect in zip(outputs, expects):
        assert np.allclose(output.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_stack_vmap(mode):
    """
    Feature: test vmap function.
    Description: test stack op vmap.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    in_axes = (-1, -1)
    nest_vmap = ops.vmap(ops.vmap(stack_forward_func, in_axes=in_axes, out_axes=0), in_axes=in_axes, out_axes=0)
    x1 = ms.Tensor(np.zeros((2, 2, 2, 2, 2, 2)).astype(np.float16))
    x2 = np.arange(16).reshape((2, 2, 2, 2)).astype(np.float16)
    x2 = ms.Tensor(np.tile(x2.reshape((2, 2, 2, 2, 1, 1)), (1, 1, 1, 1, 2, 2)))
    output = nest_vmap(x1, x2)

    expect = np.array([[[[[0, 0], [0, 0]], [[0, 1], [2, 3]]],
                        [[[0, 0], [0, 0]], [[4, 5], [6, 7]]]],
                       [[[[0, 0], [0, 0]], [[8, 9], [10, 11]]],
                        [[[0, 0], [0, 0]], [[12, 13], [14, 15]]]]]).astype(np.float16)
    expect = np.tile(expect.reshape((1, 1, 2, 2, 2, 2, 2)), (2, 2, 1, 1, 1, 1, 1))
    assert np.allclose(output.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize("dyn_shape", [True, False])  # True for dynamic shape, False for dynamic rank.
@pytest.mark.parametrize("scalar_dyn", [False])  # True is off because of bug in graph-construction while mutable.
def test_stack_forward_dynamic(mode, dyn_shape, scalar_dyn):
    """
    Feature: test forward dynamic case..
    Description: test op stack.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    x1_dyn = None
    x2_dyn = None
    if dyn_shape:
        x1_dyn = ms.Tensor(shape=[None, None, None, None], dtype=ms.float16)
        x2_dyn = ms.Tensor(shape=[None, None, None, None], dtype=ms.float16)
    else:
        x1_dyn = ms.Tensor(shape=None, dtype=ms.float16)
        x2_dyn = ms.Tensor(shape=None, dtype=ms.float16)

    axis = 2
    fwd_cell = test_utils.to_cell_obj(stack_func)
    fwd_cell.set_inputs(x1_dyn, x2_dyn, ms.mutable(axis) if scalar_dyn else axis)

    np_x1_1 = np.array([0] * 16).reshape((2, 2, 2, 2)).astype(np.float16)
    np_x1_2 = np.arange(16).reshape((2, 2, 2, 2)).astype(np.float16)
    x1_1 = ms.Tensor(np_x1_1)
    x1_2 = ms.Tensor(np_x1_2)
    output1 = fwd_cell(x1_1, x1_2, axis)
    expect2 = np.stack((np_x1_1, np_x1_2), axis)
    assert np.allclose(output1.asnumpy(), expect2)

    axis2 = 3 if scalar_dyn else axis
    shape2 = (3, 4, 5, 6) if dyn_shape else (3, 4, 5)
    num2 = reduce(lambda x, y: x * y, shape2)

    np_x2_1 = np.array([0] * num2).reshape(shape2).astype(np.float16)
    np_x2_2 = np.arange(num2).reshape(shape2).astype(np.float16)
    x2_1 = ms.Tensor(np_x2_1)
    x2_2 = ms.Tensor(np_x2_2)
    output2 = fwd_cell(x2_1, x2_2, axis2)
    expect2 = np.stack((np_x2_1, np_x2_2), axis2)
    assert np.allclose(output2.asnumpy(), expect2)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize("dyn_shape", [True])  # Turn off dynamic rank for bugs.
@pytest.mark.parametrize("scalar_dyn", [False])  # Turn off mutable for bugs.
def test_stack_backward_dynamic(mode, dyn_shape, scalar_dyn):
    """
    Feature: test backward dynamic case..
    Description: test op stack.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)

    x1_dyn = None
    x2_dyn = None
    if dyn_shape:
        x1_dyn = ms.Tensor(shape=[None, None, None, None], dtype=ms.float16)
        x2_dyn = ms.Tensor(shape=[None, None, None, None], dtype=ms.float16)
    else:
        x1_dyn = ms.Tensor(shape=None, dtype=ms.float16)
        x2_dyn = ms.Tensor(shape=None, dtype=ms.float16)

    axis = 2
    bwd_cell = test_utils.to_cell_obj(stack_bwd_func)
    bwd_cell.set_inputs(x1_dyn, x2_dyn, ms.mutable(axis) if scalar_dyn else axis)

    x1_1 = ms.Tensor(np.array([0] * 16).reshape((2, 2, 2, 2)).astype(np.float16))
    x1_2 = ms.Tensor(np.arange(16).reshape((2, 2, 2, 2)).astype(np.float16))
    outputs1 = bwd_cell(x1_1, x1_2, axis)
    expects2 = (np.ones((2, 2, 2, 2)).astype(np.float16), np.ones((2, 2, 2, 2)).astype(np.float16))
    for output, expect in zip(outputs1, expects2):
        assert np.allclose(output.asnumpy(), expect)

    axis2 = 3 if scalar_dyn else axis
    shape2 = (3, 4, 5, 6) if dyn_shape else (3, 4, 5)
    num2 = reduce(lambda x, y: x * y, shape2)

    x2_1 = ms.Tensor(np.array([0] * num2).reshape(shape2).astype(np.float16))
    x2_2 = ms.Tensor(np.arange(num2).reshape(shape2).astype(np.float16))

    outputs2 = bwd_cell(x2_1, x2_2, axis2)
    expects2 = (np.ones((3, 4, 5, 6)).astype(np.float16), np.ones((3, 4, 5, 6)).astype(np.float16))
    for output, expect in zip(outputs2, expects2):
        assert np.allclose(output.asnumpy(), expect)
