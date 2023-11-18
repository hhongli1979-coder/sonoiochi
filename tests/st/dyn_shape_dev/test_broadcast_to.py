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
from mindspore import ops
import mindspore as ms
import test_utils


@test_utils.run_with_cell
def broadcast_to_forward_func(x, shape):
    return ops.auto_generate.broadcast_to_(x, shape)


@test_utils.run_with_cell
def broadcast_to_backward_func(x, shape):
    return ops.grad(broadcast_to_forward_func, (0,))(x, shape)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_func
def test_broadcast_to_forward(mode):
    """
    Feature: Ops.
    Description: test op broadcast_to forward and backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)

    np_array = np.random.rand(1, 3, 22, 12).astype(np.float32)
    x = ms.Tensor(np_array)
    shape = (1, 3, 22, 12)
    out = broadcast_to_forward_func(x, shape)
    expect_out = np.broadcast_to(np_array, shape)
    assert (out.asnumpy() == expect_out).all()

    np_array = np.random.rand(1, 3, 12, 13).astype(np.float32)
    x = ms.Tensor(np_array)
    shape = (3, 1, 3, 12, 13)
    out = broadcast_to_forward_func(x, shape)
    expect_out = np.broadcast_to(np_array, shape)
    assert (out.asnumpy() == expect_out).all()

    np_array = np.random.rand(1, 3, 12, 12).astype(np.float32)
    x = ms.Tensor(np_array)
    shape = (1, 2, 3, 1, 3, 12, 12)
    out = broadcast_to_forward_func(x, shape)
    expect_out = np.broadcast_to(np_array, shape)
    assert (out.asnumpy() == expect_out).all()


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.float16])
def test_broadcast_to_backward(context_mode, dtype):
    """
    Feature: Auto grad.
    Description: test auto grad of op broadcast_to.
    Expectation: expect correct result.
    """
    np_array = np.random.rand(1, 3, 22, 12).astype(dtype)
    x = ms.Tensor(np_array)
    shape = (1, 3, 22, 12)
    grad = broadcast_to_backward_func(x, shape)
    expect_grad = np.ones((1, 3, 22, 12))
    assert (grad.asnumpy() == expect_grad).all()

    np_array = np.random.rand(3, 1, 3, 12, 13).astype(dtype)
    x = ms.Tensor(np_array)
    shape = (3, 1, 3, 12, 13)
    out = broadcast_to_backward_func(x, shape)
    expect_out =  np.ones(shape)
    assert (out.asnumpy() == expect_out).all()

    np_array = np.random.rand(1, 2, 3, 1, 3, 12, 12).astype(dtype)
    x = ms.Tensor(np_array)
    shape = (1, 2, 3, 1, 3, 12, 12)
    out = broadcast_to_backward_func(x, shape)
    expect_out = np.ones(shape)
    assert (out.asnumpy() == expect_out).all()



@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_broadcast_to_dynamic(context_mode):
    """
    Feature: test dynamic shape feature broadcast_to.
    Description: test dynamic shape feature broadcast_to.
    Expectation: expect correct result.
    """

    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
    shape1 = (2, 4)
    test_cell = test_utils.to_cell_obj(broadcast_to_forward_func)
    test_cell.set_inputs(x_dyn, ms.mutable(shape1, True))
    np_array1 = np.random.rand(2, 4).astype(np.float32)
    x1 = ms.Tensor(np_array1)
    out1 = test_cell(x1, shape1)
    expect1 = np.broadcast_to(np_array1, shape1)
    assert np.allclose(out1.asnumpy(), expect1, rtol=1e-4, atol=1e-4)

    np_array2 = np.random.rand(2, 3).astype(np.float32)
    x2 = ms.Tensor(np_array2)
    shape2 = (2, 3)
    out2 = test_cell(x2, shape2)
    expect2 = np.broadcast_to(np_array2, shape2)
    assert np.allclose(out2.asnumpy(), expect2, rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_broadcast_to_dynamic_rank(context_mode):
    """
    Feature: test dynamic rank feature of broadcast_to.
    Description: test dynamic rank feature of broadcast_to.
    Expectation: expect correct result.
    """

    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    shape1 = (2, 2, 4)

    test_cell = test_utils.to_cell_obj(broadcast_to_forward_func)
    test_cell.set_inputs(x_dyn, shape1)
    np_array1 = np.random.rand(2, 4).astype(np.float32)
    x1 = ms.Tensor(np_array1)
    out1 = test_cell(x1, shape1)
    expect1 = np.broadcast_to(np_array1, shape1)
    assert np.allclose(out1.asnumpy(), expect1, rtol=1e-4, atol=1e-4)

    np_array2 = np.random.rand(2, 3, 4, 6).astype(np.float32)
    x2 = ms.Tensor(np_array2)
    shape2 = (5, 2, 3, 4, 6)
    out2 = test_cell(x2, shape2)
    expect2 = np.broadcast_to(np_array2, shape2)
    assert np.allclose(out2.asnumpy(), expect2, rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_broadcast_to_backward_dynamic(context_mode):
    """
    Feature: test backward dynamic shape feature of broadcast_to.
    Description: test backward dynamic shape feature of broadcast_to.
    Expectation: expect correct result.
    """

    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
    shape1 = (2, 2, 4)
    test_cell = test_utils.to_cell_obj(broadcast_to_backward_func)
    test_cell.set_inputs(x_dyn, shape1)
    np_array1 = np.random.rand(2, 4).astype(np.float32)
    x1 = ms.Tensor(np_array1)
    out1 = test_cell(x1, shape1)
    expect1 = np.ones(shape1)
    assert np.allclose(out1.asnumpy(), expect1, rtol=1e-4, atol=1e-4)

    np_array2 = np.random.rand(2, 3).astype(np.float32)
    x2 = ms.Tensor(np_array2)
    shape2 = (5, 2, 3)
    out2 = test_cell(x2, shape2)
    expect2 = np.ones(shape2)
    assert np.allclose(out2.asnumpy(), expect2, rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_broadcast_to_backward_dynamic_rank(context_mode):
    """
    Feature: test backward dynamic rank feature of broadcast_to.
    Description: test backward dynamic rank feature of broadcast_to.
    Expectation: expect correct result.
    """

    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    shape1 = (2, 2, 4)

    test_cell = test_utils.to_cell_obj(broadcast_to_backward_func)
    test_cell.set_inputs(x_dyn, shape1)
    np_array1 = np.random.rand(2, 4).astype(np.float32)
    x1 = ms.Tensor(np_array1)
    out1 = test_cell(x1, shape1)
    expect1 = np.ones(shape1)
    assert np.allclose(out1.asnumpy(), expect1, rtol=1e-4, atol=1e-4)

    np_array2 = np.random.rand(2, 3, 4, 6).astype(np.float32)
    x2 = ms.Tensor(np_array2)
    shape2 = (5, 2, 3, 4, 6)
    out2 = test_cell(x2, shape2)
    expect1 = np.ones(shape2)
    assert np.allclose(out2.asnumpy(), expect2, rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_func
def test_broadcast_to_vmap(mode):
    """
    Feature: test vmap function.
    Description: test broadcast_to op vmap.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    in_axes = (-1, None)
    np_array = np.random.rand(1, 3, 6, 6, 2, 2).astype(np.float32)
    x = ms.Tensor(np_array)
    shape = (1, 3, 6, 6)
    net_vmap = ops.vmap(ops.vmap(broadcast_to_forward_func, in_axes=in_axes, out_axes=0), in_axes=in_axes, out_axes=0)
    out = net_vmap(x, shape)
    expect_out = np.broadcast_to(np_array.transpose((5, 4, 0, 1, 2, 3)), (2, 2, 1, 3, 6, 6))
    assert np.allclose(out.asnumpy(), expect_out, rtol=1e-4, atol=1e-4)


# 预计需要加用例类型：
# 正反向 done
# 正反向动态shape
# 正反向动态rank
# 正反向shape为mutable
# vmap用例
