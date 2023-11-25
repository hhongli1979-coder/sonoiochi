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
from mindspore import ops, Tensor
import test_utils


def unstack_fwd_func(x, axis):
    return ops.auto_generate.unstack(x, axis)


@test_utils.run_with_cell
def unstack_forward_func(x):
    return unstack_fwd_func(x, 0)


def unstack_bwd_func(x, axis):
    return ops.grad(unstack_fwd_func, (0,))(x, axis)


@test_utils.run_with_cell
def unstack_backward_func(x):
    return unstack_bwd_func(x, 0)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_unstack_forward(mode):
    """
    Feature: Ops.
    Description: test op unstack.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)

    np_x1 = np.zeros((2, 2, 2, 2)).astype(np.float16)
    np_x2 = np.arange(16).reshape((2, 2, 2, 2)).astype(np.float16)
    x = Tensor(np.stack((np_x1, np_x2), 0))
    outputs = unstack_forward_func(x)
    expects = (np_x1, np_x2)
    for output, expect in zip(outputs, expects):
        assert np.allclose(output.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_unstack_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op unstack.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    x = ms.Tensor(np.random.rand(2, 2, 2, 2, 2).astype(np.float16))
    output = unstack_backward_func(x)
    expect = np.ones((2, 2, 2, 2, 2)).astype(np.float16)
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
    in_axes = -1
    out_axes = (0, 0)
    nest_vmap = ops.vmap(ops.vmap(unstack_forward_func, in_axes=in_axes, out_axes=0),
                         in_axes=in_axes, out_axes=out_axes)

    np_x1 = np.zeros((2, 2, 2, 2)).astype(np.float16)
    np_x2 = np.arange(16).reshape((2, 2, 2, 2)).astype(np.float16)
    x = Tensor(np.tile(np.stack((np_x1, np_x2), 0).reshape((2, 2, 2, 2, 2, 1, 1)), (1, 1, 1, 1, 1, 2, 2)))
    outputs = nest_vmap(x)

    expects = (np.tile(np_x1.reshape((1, 1, 2, 2, 2, 2)), (2, 2, 1, 1, 1, 1)),
               np.tile(np_x2.reshape((1, 1, 2, 2, 2, 2)), (2, 2, 1, 1, 1, 1)))
    for output, expect in zip(outputs, expects):
        assert np.allclose(output.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_unstack_forward_dynamic(mode):
    """
    Feature: test forward dynamic case with known output-number.
    Description: test op unstack.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    axis = 1
    x_dyn = None
    x_dyn = ms.Tensor(shape=[None, 2, None, None, None], dtype=ms.float16)

    fwd_cell = test_utils.to_cell_obj(unstack_fwd_func)
    fwd_cell.set_inputs(x_dyn, axis)

    np_x1_1 = np.zeros((3, 3, 3, 3)).astype(np.float16)
    np_x1_2 = np.arange(81).reshape((3, 3, 3, 3)).astype(np.float16)
    x1 = Tensor(np.stack((np_x1_1, np_x1_2), axis))
    outputs1 = fwd_cell(x1, axis)
    expects1 = (np_x1_1, np_x1_2)
    for output, expect in zip(outputs1, expects1):
        assert np.allclose(output.asnumpy(), expect)

    shape2 = (3, 4, 5, 6)
    num2 = reduce(lambda x, y: x * y, shape2)
    np_x2_1 = np.zeros(shape2).astype(np.float16)
    np_x2_2 = np.arange(num2).reshape(shape2).astype(np.float16)
    x2 = Tensor(np.stack((np_x2_1, np_x2_2), axis))
    outputs2 = fwd_cell(x2, axis)
    expects2 = (np_x2_1, np_x2_2)
    for output, expect in zip(outputs2, expects2):
        assert np.allclose(output.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize("dyn_mode", ["dyn_shape", "dyn_rank"])
@pytest.mark.parametrize("scalar_dyn", [False])  # Turn 'True' off for bug in graph-construnction.
def test_unstack_fwd_dyn_output_dynamic_len(mode, dyn_mode, scalar_dyn):
    """
    Feature: test forward dynamic case, dynamic output length.
    Description: test op unstack.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    x_dyn = None
    is_dyn_shape = dyn_mode == "dyn_shape"
    if is_dyn_shape:
        x_dyn = ms.Tensor(shape=[None, None, None, None, None], dtype=ms.float16)
    else:
        x_dyn = ms.Tensor(shape=None, dtype=ms.float16)

    axis = 0
    fwd_cell = test_utils.to_cell_obj(unstack_fwd_func)
    fwd_cell.set_inputs(x_dyn, ms.mutable(axis) if scalar_dyn else axis)

    np_x1_1 = np.zeros((2, 2, 2, 2)).astype(np.float16)
    np_x1_2 = np.arange(16).reshape((2, 2, 2, 2)).astype(np.float16)
    x1 = Tensor(np.stack((np_x1_1, np_x1_2), axis))
    outputs1 = fwd_cell(x1, axis)
    expects1 = (np_x1_1, np_x1_2)
    for output, expect in zip(outputs1, expects1):
        assert np.allclose(output.asnumpy(), expect)

    axis2 = 1 if scalar_dyn else axis
    shape2 = (3, 4, 5, 6) if is_dyn_shape else (3, 4, 5)
    num2 = reduce(lambda x, y: x * y, shape2)
    np_x2_1 = np.zeros(shape2).astype(np.float16)
    np_x2_2 = np.arange(num2).reshape(shape2).astype(np.float16)
    x2 = Tensor(np.stack((np_x2_1, np_x2_2), axis2))
    outputs2 = fwd_cell(x2, axis2)
    expects2 = (np_x2_1, np_x2_2)
    for output, expect in zip(outputs2, expects2):
        assert np.allclose(output.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize("dyn_mode", ["dyn_shape"])  # Trun "dyn_rank" off for bad dynamic-len-out support in ops.grad.
def test_unstack_backward_dynamic(mode, dyn_mode):
    """
    Feature: test backward dynamic case..
    Description: test op unstack.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    x_dyn = None
    is_dyn_shape = dyn_mode == "dyn_shape"
    if is_dyn_shape:
        # Axis dim cannot be variable now for not supported in ops.grad.
        x_dyn = ms.Tensor(shape=[2, None], dtype=ms.float16)
    else:
        x_dyn = ms.Tensor(shape=None, dtype=ms.float16)

    axis = 0
    bwd_cell = test_utils.to_cell_obj(unstack_bwd_func)
    bwd_cell.set_inputs(x_dyn, axis)

    shape1 = (2, 2)
    x1 = ms.Tensor(np.random.rand(*shape1).astype(np.float16))
    output1 = bwd_cell(x1, axis)
    expect1 = np.ones(shape1).astype(np.float16)
    assert np.allclose(output1.asnumpy(), expect1)

    shape2 = (2, 4) if is_dyn_shape else (3, 4, 5)
    x2 = ms.Tensor(np.random.rand(*shape2).astype(np.float16))
    output2 = bwd_cell(x2, axis)
    expect2 = np.ones(shape2).astype(np.float16)
    assert np.allclose(output2.asnumpy(), expect2)
