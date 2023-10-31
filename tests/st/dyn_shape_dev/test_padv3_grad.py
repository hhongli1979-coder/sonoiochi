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
def padv3_grad_forward_func(x, padding, mode, paddings_contiguous):
    return ops.auto_generate.pad_v3_grad(x, padding, mode, paddings_contiguous)


def padv3_grad_dynamic_func(x, padding, mode, paddings_contiguous):
    return ops.auto_generate.pad_v3_grad(x, padding, mode, paddings_contiguous)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_padv3_grad_op_forward(context_mode):
    """
    Feature: Ops.
    Description: test op padv3 grad forward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = ms.Tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=ms.float32).reshape((1, 2, 4))
    padding = ms.Tensor(np.array([1, 1]).astype(np.int64))
    mode = 'circular'
    paddings_contiguous = True
    out = padv3_grad_forward_func(x, padding, mode, paddings_contiguous)
    # expect_out = np.array([1., 16., 64.]).astype(np.float32)
    # np.testing.assert_allclose(out.asnumpy(), expect_out, rtol=1e-4)
    print("out:", out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_padv3_grad_op_dynamic_shape(context_mode):
    """
    Feature: Ops.
    Description: test op padv3 grad dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=[None, None, None], dtype=ms.float32)
    x1 = ms.Tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=ms.float32).reshape((1, 2, 4))
    padding = ms.Tensor(np.array([1, 1]).astype(np.int64))
    mode = 'circular'
    paddings_contiguous = True

    test_cell = test_utils.to_cell_obj(padv3_grad_dynamic_func)
    test_cell.set_inputs(x_dyn, padding, mode, paddings_contiguous)
    out = test_cell(x1, padding, mode, paddings_contiguous)
    expect_out = padv3_grad_forward_func(x1, padding, mode, paddings_contiguous)
    np.testing.assert_allclose(out.asnumpy(), expect_out.asnumpy(), rtol=1e-4)
    print("out1:", out)

    x2 = ms.Tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=ms.float32).reshape((2, 2, 2))
    out = test_cell(x2, padding, mode, paddings_contiguous)
    expect_out = padv3_grad_forward_func(x2, padding, mode, paddings_contiguous)
    np.testing.assert_allclose(out.asnumpy(), expect_out.asnumpy(), rtol=1e-4)
    print("out2:", out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_padv3_grad_op_dynamic_rank(context_mode):
    """
    Feature: Ops.
    Description: test op padv3 grad dynamic rank.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    x1 = ms.Tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=ms.float32).reshape((1, 2, 4))
    padding = ms.Tensor(np.array([1, 1]).astype(np.int64))
    mode = 'circular'
    paddings_contiguous = True

    test_cell = test_utils.to_cell_obj(padv3_grad_dynamic_func)
    test_cell.set_inputs(x_dyn, padding, mode, paddings_contiguous)
    out = test_cell(x1, padding, mode, paddings_contiguous)
    expect_out = padv3_grad_forward_func(x1, padding, mode, paddings_contiguous)
    np.testing.assert_allclose(out.asnumpy(), expect_out.asnumpy(), rtol=1e-4)
    print("out1:", out)

    x2 = ms.Tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=ms.float32).reshape((2, 2, 2))
    out = test_cell(x2, padding, mode, paddings_contiguous)
    expect_out = padv3_grad_forward_func(x2, padding, mode, paddings_contiguous)
    np.testing.assert_allclose(out.asnumpy(), expect_out.asnumpy(), rtol=1e-4)
    print("out2:", out)