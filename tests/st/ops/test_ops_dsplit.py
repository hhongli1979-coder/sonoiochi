# Copyright 2025 Huawei Technologies Co., Ltd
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
from tests.st.utils import test_utils
from tests.mark_utils import arg_mark

import mindspore as ms
from mindspore import Tensor, context
from mindspore import mint


@test_utils.run_with_cell
def dsplit_forward_func_for_tensor(input_x, indices_or_sections):
    return input_x.dsplit(indices_or_sections)


@test_utils.run_with_cell
def dsplit_sections_forward_func(input_x, indices_or_sections):
    return mint.dsplit(input_x, indices_or_sections)


@test_utils.run_with_cell
def dsplit_indices_forward_func(input_x, indices_or_sections):
    return mint.dsplit(input_x, indices_or_sections)


@test_utils.run_with_cell
def dsplit_sections_backward_func(input_x, indices_or_sections):
    return ms.grad(dsplit_sections_forward_func, (0,))(
        input_x, indices_or_sections
    )


@test_utils.run_with_cell
def dsplit_indices_backward_func(input_x, indices_or_sections):
    return ms.grad(dsplit_indices_forward_func, (0,))(
        input_x, indices_or_sections
    )


@test_utils.run_with_cell
def dsplit_tensor_backward_func(input_x, indices_or_sections):
    return ms.grad(dsplit_forward_func_for_tensor, (0,))(
        input_x, indices_or_sections
    )


def set_mode(mode):
    """
    set mode
    """
    if mode == "KBK":
        context.set_context(mode=context.GRAPH_MODE, jit_config={"jit_level": "O0"})
    else:
        context.set_context(mode=context.PYNATIVE_MODE)


@arg_mark(
    plat_marks=["platform_ascend"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["PYBOOST", "KBK"])
def test_dsplit(mode):
    """
    Feature: dsplit
    Description: test mint.dsplit
    Expectation: expect correct result.
    """
    set_mode(mode)

    input_np = np.arange(2 * 3 * 4).reshape(2, 3, 4).astype(np.float32)
    input_ms = Tensor(input_np, dtype=ms.float32)

    out_sections = dsplit_sections_forward_func(input_ms, 2)
    out_sections_expect = (
        np.array([[[0, 1], [4, 5], [8, 9]], [[12, 13], [16, 17], [20, 21]]]).astype(np.float32),
        np.array([[[2, 3], [6, 7], [10, 11]], [[14, 15], [18, 19], [22, 23]]]).astype(np.float32)
    )
    np.testing.assert_allclose(out_sections[0].asnumpy(), out_sections_expect[0], rtol=1e-3)
    np.testing.assert_allclose(out_sections[1].asnumpy(), out_sections_expect[1], rtol=1e-3)

    out_sections_grad = dsplit_sections_backward_func(input_ms, 2)
    out_sections_grad_expect = np.ones((2, 3, 4))
    np.testing.assert_allclose(out_sections_grad.asnumpy(), out_sections_grad_expect, rtol=1e-3)

    out_indices = dsplit_indices_forward_func(input_ms, (1, 3, 1))
    out_indices_expect = (
        np.array([[[0], [4], [8]], [[12], [16], [20]]]).astype(np.float32),
        np.array([[[1, 2], [5, 6], [9, 10]], [[13, 14], [17, 18], [21, 22]]]).astype(np.float32),
        np.array([]).astype(np.float32),
        np.array([[[1, 2, 3], [5, 6, 7], [9, 10, 11]], [[13, 14, 15], [17, 18, 19], [21, 22, 23]]]).astype(np.float32),
    )
    np.testing.assert_allclose(out_indices[0].asnumpy(), out_indices_expect[0], rtol=1e-3)
    np.testing.assert_allclose(out_indices[1].asnumpy(), out_indices_expect[1], rtol=1e-3)
    np.testing.assert_allclose(out_indices[3].asnumpy(), out_indices_expect[3], rtol=1e-3)

    out_indices_grad = dsplit_indices_backward_func(input_ms, (1, 3, 1))
    out_indices_grad_expect = np.array([[[1., 2., 2., 1], [1., 2., 2., 1], [1., 2., 2., 1]],
                                        [[1., 2., 2., 1], [1., 2., 2., 1], [1., 2., 2., 1]]])
    print(out_indices_grad)
    np.testing.assert_allclose(out_indices_grad.asnumpy(), out_indices_grad_expect, rtol=1e-3)


@arg_mark(
    plat_marks=['platform_ascend', 'platform_gpu',
                'cpu_linux', 'cpu_windows', 'cpu_macos'],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["PYBOOST", "KBK"])
def test_dsplit_for_tensor(mode):
    """
    Feature: dsplit
    Description: test tensor.dsplit
    Expectation: expect correct result.
    """
    set_mode(mode)

    input_np = np.arange(2 * 3 * 4).reshape(2, 3, 4).astype(np.float32)
    input_ms = Tensor(input_np, dtype=ms.float32)

    out_sections = dsplit_forward_func_for_tensor(input_ms, [2, 3])
    out_sections_expect = (
        np.array([[[0., 1.], [4, 5], [8, 9]], [[12, 13], [16, 17], [20, 21]]]).astype(np.float32),
        np.array([[[2], [6], [10]], [[14], [18], [22]]]).astype(np.float32),
        np.array([[[3], [7], [11]], [[15], [19], [23]]]).astype(np.float32)
    )
    np.testing.assert_allclose(out_sections[0].asnumpy(), out_sections_expect[0], rtol=1e-3)
    np.testing.assert_allclose(out_sections[1].asnumpy(), out_sections_expect[1], rtol=1e-3)
    np.testing.assert_allclose(out_sections[2].asnumpy(), out_sections_expect[2], rtol=1e-3)
