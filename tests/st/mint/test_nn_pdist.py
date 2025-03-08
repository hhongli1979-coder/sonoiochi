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

import numpy as np
import pytest
from scipy.spatial.distance import pdist
import mindspore as ms
from mindspore import mint, Tensor, context, jit, JitConfig
from mindspore.ops.functional import vmap
from tests.mark_utils import arg_mark
from tests.st.ops.ops_binary_cases import ops_binary_cases, OpsBinaryCase
from tests.st.utils.test_utils import run_with_cell
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)


def generate_expect_forward_output(x, p):
    return pdist(x, metric="minkowski", p=p)


@run_with_cell
def pdist_forward_func(x, p):
    return mint.nn.functional.pdist(x, p)


@run_with_cell
def pdist_forward_vmap_func(x):
    return mint.nn.functional.pdist(x)


@run_with_cell
def pdist_backward_func(x, p):
    grad_fn = ms.grad(pdist_forward_func)
    return grad_fn(x, p)


@arg_mark(
    plat_marks=["platform_ascend"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_mint_pdist_std(mode):
    """
    Feature: mint.pdist
    Description: test the cdist on cpu.
    Expectation: success
    """
    x = generate_random_input((3, 4), np.float32)
    x_to_grad = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]).astype(np.float32)
    expected_grad = np.array(
        [[-1.41421356, -1.41421356], [0.0, 0.0], [1.41421356, 1.41421356]]
    ).astype(np.float32)
    p = 2.0

    expect_forward = generate_expect_forward_output(x, p)

    if mode == "pynative":
        ms.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = pdist_forward_func(ms.Tensor(x), p)
        output_grad = pdist_backward_func(ms.Tensor(x_to_grad), p)
    elif mode == "KBK":
        output_forward = (
            jit(pdist_forward_func, jit_config=JitConfig(jit_level="O0"))
        )(ms.Tensor(x), p)
        output_grad = (jit(pdist_backward_func, jit_config=JitConfig(jit_level="O0")))(
            ms.Tensor(x_to_grad), p
        )

    assert np.allclose(output_forward.asnumpy(), expect_forward)
    assert np.allclose(output_grad.asnumpy(), expected_grad)


@arg_mark(
    plat_marks=[
        "cpu_linux",
        "cpu_windows",
        "cpu_macos",
    ],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
def test_mint_pdist_dynamic_shape():
    tensor_x1 = ms.Tensor(generate_random_input((2, 3), np.float32))
    tensor_x2 = ms.Tensor(generate_random_input((4, 5), np.float32))

    TEST_OP(
        pdist_forward_func,
        [[tensor_x1, 2.0], [tensor_x2, 3.0]],
        "pdist",
        disable_mode=["GRAPH_MODE"],
        disable_input_check=True,
    )
