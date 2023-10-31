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
def padv3_forward_func(x, padding, value, mode, paddings_contiguous):
    return ops.auto_generate.pad_v3(x, padding, value, mode, paddings_contiguous)


@test_utils.run_with_cell
def padv3_backward_func(x, padding, value, mode, paddings_contiguous):
    return ops.grad(padv3_forward_func, (0, 1))(x, padding, value, mode, paddings_contiguous)


@test_utils.run_with_cell
def padv3_vmap_func(x, padding, value, mode, paddings_contiguous):
    axes = (-1, None, None, None, None)
    return ops.vmap(padv3_forward_func, in_axes=axes, out_axes=0)(x, padding, value, mode, paddings_contiguous)


def padv3_dynamic_func(x, padding, value, mode, paddings_contiguous):
    return ops.auto_generate.pad_v3(x, padding, value, mode, paddings_contiguous)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_padv3_op_forward(context_mode):
    """
    Feature: Ops.
    Description: test op padv3 forward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = ms.Tensor(np.array([0., 1., 2.]).astype(np.float32))
    padding = ms.Tensor(np.array([1, 0, 1, 0]).astype(np.int64))
    value = ms.Tensor(np.array([1.5]).astype(np.float32))
    mode = 'constant'
    paddings_contiguous = True
    out = padv3_forward_func(x, padding, value, mode, paddings_contiguous)
    # expect_out = np.array([1., 16., 64.]).astype(np.float32)
    # np.testing.assert_allclose(out.asnumpy(), expect_out, rtol=1e-4)
    print("out:", out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_padv3_op_backward(context_mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op padv3.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = ms.Tensor(np.array([0., 1., 2.]).astype(np.float32))
    padding = ms.Tensor(np.array([1, 0, 1, 0]).astype(np.int64))
    value = ms.Tensor(np.array([1.5]).astype(np.float32))
    mode = 'constant'
    paddings_contiguous = True
    grads = padv3_backward_func(x, padding, value, mode, paddings_contiguous)
    # expect_out = np.array([[2., 32., 48.], [0., 11.0903549, 88.7228394]]).astype(np.float32)
    # np.testing.assert_allclose(grads[0].asnumpy(), expect_out[0], rtol=1e-3)
    # np.testing.assert_allclose(grads[1].asnumpy(), expect_out[1], rtol=1e-3)
    print("grads:", grads)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_padv3_op_vmap(context_mode):
    """
    Feature: test vmap function.
    Description: test padv3 op vmap.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = ms.Tensor(np.array([0., 1., 2.]).astype(np.float32))
    padding = ms.Tensor(np.array([1, 0, 1, 0]).astype(np.int64))
    value = ms.Tensor(np.array([1.5]).astype(np.float32))
    mode = 'constant'
    paddings_contiguous = True
    out = padv3_vmap_func(x, padding, value, mode, paddings_contiguous)
    # expect_out = np.array([[1., 4., 27.], [27., 4., 1.]]).astype(np.float32)
    # np.testing.assert_allclose(out.asnumpy(), expect_out, rtol=1e-3)
    print("vmap:", out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_padv3_op_dynamic_shape(context_mode):
    """
    Feature: Ops.
    Description: test op padv3 dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
    x1 = ms.Tensor(np.array([0., 1., 2.]).astype(np.float32))
    padding = ms.Tensor(np.array([1, 0, 1, 0]).astype(np.int64))
    value = ms.Tensor(np.array([1.5]).astype(np.float32))
    mode = 'constant'
    paddings_contiguous = True

    test_cell = test_utils.to_cell_obj(padv3_dynamic_func)
    test_cell.set_inputs(x_dyn, padding, value, mode, paddings_contiguous)
    out = test_cell(x1, padding, value, mode, paddings_contiguous)
    expect_out = padv3_forward_func(x1, padding, value, mode, paddings_contiguous)
    np.testing.assert_allclose(out.asnumpy(), expect_out.asnumpy(), rtol=1e-4)
    print("out1:", out)

    x2 = ms.Tensor(np.array([4., 1., 2.]).astype(np.float32))
    out = test_cell(x2, padding, value, mode, paddings_contiguous)
    expect_out = padv3_forward_func(x2, padding, value, mode, paddings_contiguous)
    np.testing.assert_allclose(out.asnumpy(), expect_out.asnumpy(), rtol=1e-4)
    print("out2:", out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_padv3_op_dynamic_rank(context_mode):
    """
    Feature: Ops.
    Description: test op padv3 dynamic rank.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    x1 = ms.Tensor(np.array([0., 1., 2.]).astype(np.float32))
    padding = ms.Tensor(np.array([1, 0, 1, 0]).astype(np.int64))
    value = ms.Tensor(np.array([1.5]).astype(np.float32))
    mode = 'constant'
    paddings_contiguous = True

    test_cell = test_utils.to_cell_obj(padv3_dynamic_func)
    test_cell.set_inputs(x_dyn, padding, value, mode, paddings_contiguous)
    out = test_cell(x1, padding, value, mode, paddings_contiguous)
    expect_out = padv3_forward_func(x1, padding, value, mode, paddings_contiguous)
    np.testing.assert_allclose(out.asnumpy(), expect_out.asnumpy(), rtol=1e-4)
    print("out1:", out)

    x2 = ms.Tensor(np.array([4., 1., 2.]).astype(np.float32))
    out = test_cell(x2, padding, value, mode, paddings_contiguous)
    expect_out = padv3_forward_func(x2, padding, value, mode, paddings_contiguous)
    np.testing.assert_allclose(out.asnumpy(), expect_out.asnumpy(), rtol=1e-4)
    print("out2:", out)