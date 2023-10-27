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

"""
Test TupleToTensor op.
"""

import numpy as np
import pytest
from mindspore import ops
from mindspore.ops.operrations.manually_defined._inner import tuple_to_tensor_
import mindspore as ms
import test_utils


@test_utils.run_with_cell
def tuple_to_tensor_forward_func(x):
    shape = ops.shape(x)
    return tuple_to_tensor_(shape, ms.int64)


@test_utils.run_with_cell
def tuple_to_tensor_backward_func(x):
    return ops.grad(tuple_to_tensor_forward_func, (0,))(x)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tuple_to_tensor_forward(mode):
    """
    Feature: Ops.
    Description: test op tuple_to_tensor.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    x = ms.Tensor(np.ones((2, 3, 4)).astype(np.float32))
    out = tuple_to_tensor_forward_func(x)
    expect = np.array([2, 3, 4]).astype(np.int64)
    assert (out.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tuple_to_tensor_backward(mode):
    """
    Feature: Ops.
    Description: test op tuple_to_tensor.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    x = ms.Tensor(np.ones((2, 3, 4)).astype(np.float32))
    outputs = tuple_to_tensor_backward_func(x)
    expects = (np.array(0),) * 3
    for output, expect in zip(outputs, expects):
        assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tuple_to_tensor_vmap(mode):
    """
    Feature: Ops.
    Description: test op tuple_to_tensor.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    in_axes = -1
    x = ms.Tensor(np.ones((2, 3, 4, 2, 2)).astype(np.float32))
    inner_vmap = ops.vmap(tuple_to_tensor_forward_func, in_axes=in_axes, out_axes=0)
    nest_vmap = ops.vmap(inner_vmap, in_axes=in_axes, out_axes=0)
    out = nest_vmap(x)
    expect = np.array([[[2, 3, 4], [2, 3, 4]], [[2, 3, 4], [2, 3, 4]]]).astype(np.float32)
    assert (out.asnumpy() == expect).all()
