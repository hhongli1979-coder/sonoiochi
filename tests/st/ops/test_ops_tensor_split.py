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
def tensor_split_forward_func_for_tensor(input_x, indices_or_sections, dim):
    return input_x.tensor_split(indices_or_sections, dim)


@test_utils.run_with_cell
def tensor_split_sections_forward_func(input_x, indices_or_sections, dim):
    return mint.tensor_split(input_x, indices_or_sections, dim)


@test_utils.run_with_cell
def tensor_split_indices_forward_func(input_x, indices_or_sections, dim):
    return mint.tensor_split(input_x, indices_or_sections, dim)


@test_utils.run_with_cell
def tensor_split_tensor_forward_func(input_x, indices_or_sections, dim):
    return mint.tensor_split(input_x, indices_or_sections, dim)


@test_utils.run_with_cell
def tensor_split_sections_backward_func(input_x, indices_or_sections, dim):
    return ms.grad(tensor_split_sections_forward_func, (0,))(
        input_x, indices_or_sections, dim
    )


@test_utils.run_with_cell
def tensor_split_indices_backward_func(input_x, indices_or_sections, dim):
    return ms.grad(tensor_split_indices_forward_func, (0,))(
        input_x, indices_or_sections, dim
    )


@test_utils.run_with_cell
def tensor_split_tensor_backward_func(input_x, indices_or_sections, dim):
    return ms.grad(tensor_split_tensor_forward_func, (0,))(
        input_x, indices_or_sections, dim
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
@pytest.mark.parametrize("mode", ["PYBOOST"])
def test_tensor_split(mode):
    """
    Feature: tensor_split
    Description: test mint.tensor_split
    Expectation: expect correct result.
    """
    set_mode(mode)

    input_np = np.arange(5 * 3).reshape(5, 3).astype(np.float32)
    input_ms = Tensor(input_np, dtype=ms.float32)

    out_sections = tensor_split_sections_forward_func(input_ms, 3, 0)
    out_sections_expect = (
        np.array([[0., 1., 2.], [3., 4., 5.]]).astype(np.float32),
        np.array([[6., 7., 8.], [9., 10., 11.]]).astype(np.float32),
        np.array([[12., 13., 14.]]).astype(np.float32)
    )
    np.testing.assert_allclose(out_sections[0].asnumpy(), out_sections_expect[0], rtol=1e-3)
    np.testing.assert_allclose(out_sections[1].asnumpy(), out_sections_expect[1], rtol=1e-3)
    np.testing.assert_allclose(out_sections[2].asnumpy(), out_sections_expect[2], rtol=1e-3)

    out_sections_grad = tensor_split_sections_backward_func(input_ms, 3, 0)
    out_sections_grad_expect = np.array([[1., 1., 1.],
                                         [1., 1., 1.],
                                         [1., 1., 1.],
                                         [1., 1., 1.],
                                         [1., 1., 1.]])
    np.testing.assert_allclose(out_sections_grad.asnumpy(), out_sections_grad_expect, rtol=1e-3)

    out_indices = tensor_split_indices_forward_func(input_ms, (1, 3, 1), 0)
    out_indices_expect = (
        np.array([[0., 1., 2.]]).astype(np.float32),
        np.array([[3., 4., 5.], [6., 7., 8.]]).astype(np.float32),
        np.array([]).astype(np.float32),
        np.array([[3., 4., 5.], [6., 7., 8.],
                  [9., 10., 11.], [12., 13., 14.]]).astype(np.float32),
    )
    np.testing.assert_allclose(out_indices[0].asnumpy(), out_indices_expect[0], rtol=1e-3)
    np.testing.assert_allclose(out_indices[1].asnumpy(), out_indices_expect[1], rtol=1e-3)
    np.testing.assert_allclose(out_indices[3].asnumpy(), out_indices_expect[3], rtol=1e-3)

    out_indices_grad = tensor_split_indices_backward_func(input_ms, (1, 3, 1), 0)
    out_indices_grad_expect = np.array([[1., 1., 1.],
                                        [2., 2., 2.],
                                        [2., 2., 2.],
                                        [1., 1., 1.],
                                        [1., 1., 1.]])
    np.testing.assert_allclose(out_indices_grad.asnumpy(), out_indices_grad_expect, rtol=1e-3)

    out_tensor_indices = tensor_split_tensor_forward_func(input_ms, Tensor([1, 3, 1], dtype=ms.int64), 0)
    np.testing.assert_allclose(out_tensor_indices[0].asnumpy(), out_indices_expect[0], rtol=1e-3)
    np.testing.assert_allclose(out_tensor_indices[1].asnumpy(), out_indices_expect[1], rtol=1e-3)
    np.testing.assert_allclose(out_tensor_indices[3].asnumpy(), out_indices_expect[3], rtol=1e-3)

    out_tensor_indices_grad = tensor_split_tensor_backward_func(input_ms, Tensor([1, 3, 1], dtype=ms.int64), 0)
    np.testing.assert_allclose(out_tensor_indices_grad.asnumpy(), out_indices_grad_expect, rtol=1e-3)


@arg_mark(
    plat_marks=["platform_ascend"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["PYBOOST", "KBK"])
def test_tensor_split_kbk(mode):
    """
    Feature: tensor_split
    Description: test mint.tensor_split
    Expectation: expect correct result.
    """
    set_mode(mode)
    # ms.set_context(save_graphs=2, save_graphs_path="./ir")

    input_np = np.arange(6 * 3).reshape(6, 3).astype(np.float32)
    input_ms = Tensor(input_np, dtype=ms.float32)

    out_sections = tensor_split_sections_forward_func(input_ms, 4, 0)
    out_sections_expect = (
        np.array([[0., 1., 2.], [3., 4., 5.]]).astype(np.float32),
        np.array([[6., 7., 8.], [9., 10., 11.]]).astype(np.float32),
        np.array([[12., 13., 14.]]).astype(np.float32),
        np.array([[15, 16, 17]]).astype(np.float32)
    )
    print(out_sections)
    np.testing.assert_allclose(out_sections[0].asnumpy(), out_sections_expect[0], rtol=1e-3)
    np.testing.assert_allclose(out_sections[1].asnumpy(), out_sections_expect[1], rtol=1e-3)
    np.testing.assert_allclose(out_sections[2].asnumpy(), out_sections_expect[2], rtol=1e-3)

    # out_sections_grad = tensor_split_sections_backward_func(input_ms, 3, 0)
    # out_sections_grad_expect = np.array([[1., 1., 1.],
    #                                      [1., 1., 1.],
    #                                      [1., 1., 1.],
    #                                      [1., 1., 1.],
    #                                      [1., 1., 1.]])
    # np.testing.assert_allclose(out_sections_grad.asnumpy(), out_sections_grad_expect, rtol=1e-3)

    out_indices = tensor_split_indices_forward_func(input_ms, (2, 3), 0)
    out_indices_expect = (
        np.array([[0., 1., 2.], [3, 4, 5]]).astype(np.float32),
        np.array([[6., 7., 8.]]).astype(np.float32),
        np.array([[9., 10., 11.], [12., 13., 14.], [15., 16., 17.]]).astype(np.float32),
    )

    np.testing.assert_allclose(out_indices[0].asnumpy(), out_indices_expect[0], rtol=1e-3)
    np.testing.assert_allclose(out_indices[1].asnumpy(), out_indices_expect[1], rtol=1e-3)
    np.testing.assert_allclose(out_indices[2].asnumpy(), out_indices_expect[2], rtol=1e-3)

    # out_indices_grad = tensor_split_indices_backward_func(input_ms, (2, 4), 0)
    # out_indices_grad_expect = np.array([[1., 1., 1.],
    #                                     [1., 1., 1.],
    #                                     [1., 1., 1.],
    #                                     [1., 1., 1.],
    #                                     [1., 1., 1.],
    #                                     [1., 1., 1.]])
    # print(out_indices_grad)
    # np.testing.assert_allclose(out_indices_grad.asnumpy(), out_indices_grad_expect, rtol=1e-3)

    out_tensor_indices = tensor_split_tensor_forward_func(input_ms, Tensor([2, 3], dtype=ms.int64), 0)
    np.testing.assert_allclose(out_tensor_indices[0].asnumpy(), out_indices_expect[0], rtol=1e-3)
    np.testing.assert_allclose(out_tensor_indices[1].asnumpy(), out_indices_expect[1], rtol=1e-3)
    np.testing.assert_allclose(out_tensor_indices[2].asnumpy(), out_indices_expect[2], rtol=1e-3)

    # out_tensor_indices_grad = tensor_split_tensor_backward_func(input_ms, Tensor([1, 3, 1], dtype=ms.int64), 0)
    # np.testing.assert_allclose(out_tensor_indices_grad.asnumpy(), out_indices_grad_expect, rtol=1e-3)


@arg_mark(
    plat_marks=['platform_ascend', 'platform_gpu',
                'cpu_linux', 'cpu_windows', 'cpu_macos'],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["PYBOOST", "KBK"])
def test_tensor_split_for_tensor(mode):
    """
    Feature: tensor_split
    Description: test tensor.tensor_split
    Expectation: expect correct result.
    """
    set_mode(mode)

    input_np = np.arange(5 * 3).reshape(5, 3).astype(np.float32)
    input_ms = Tensor(input_np, dtype=ms.float32)

    out_sections = tensor_split_forward_func_for_tensor(input_ms, [2, 3], 0)
    out_sections_expect = (
        np.array([[0., 1., 2.], [3., 4., 5.]]).astype(np.float32),
        np.array([[6., 7., 8.]]).astype(np.float32),
        np.array([[9., 10., 11.], [12., 13., 14.]]).astype(np.float32)
    )
    np.testing.assert_allclose(out_sections[0].asnumpy(), out_sections_expect[0], rtol=1e-3)
    np.testing.assert_allclose(out_sections[1].asnumpy(), out_sections_expect[1], rtol=1e-3)
    np.testing.assert_allclose(out_sections[2].asnumpy(), out_sections_expect[2], rtol=1e-3)
