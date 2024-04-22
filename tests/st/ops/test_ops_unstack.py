# Copyright 2024 Huawei Technologies Co., Ltd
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
from mindspore import ops, Tensor, mutable
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.st.utils import test_utils


def unstack_fwd_func(x, axis):
    return ops.unstack(x, axis)


@test_utils.run_with_cell
def unstack_forward_func(x, axis=0):
    return unstack_fwd_func(x, axis)


def unstack_bwd_func(x, axis):
    return ops.grad(unstack_fwd_func, (0,))(x, axis)


@test_utils.run_with_cell
def unstack_backward_func(x, axis=0):
    return unstack_bwd_func(x, axis)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_unstack_forward_backward(mode):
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


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_unstack_dynamic_shape(mode):
    """
    Feature: Test dynamic shape.
    Description: test function div dynamic feature.
    Expectation: expect correct result.
    """
    axis = 0
    axis_dyn = mutable(axis)
    x1 = ms.Tensor(np.random.rand(3, 4, 5).astype(np.float16))
    x2 = ms.Tensor(np.random.rand(2, 2, 2, 2).astype(np.float16))
    TEST_OP(unstack_forward_func, [[x1, axis_dyn], [x2, axis_dyn]], grad=True, mode=mode)
