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
import mindspore as ms
from tests.st.utils import test_utils
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark


@test_utils.run_with_cell
def trace_forward_func(a):
    return a.trace()


@test_utils.run_with_cell
def trace_backward_func(a):
    return ms.grad(trace_forward_func, (0))(a)


@test_utils.run_with_cell
def trace_v2_forward_func(a, offset=0, axis1=0, axis2=1):
    return a.trace(offset, axis1, axis2, dtype=None)


@test_utils.run_with_cell
def trace_v2_backward_func(a, offset=0, axis1=0, axis2=1):
    return ms.grad(trace_v2_forward_func, (0))(a, offset, axis1, axis2)


def _count_unequal_element(data_expected, data_me, rtol, atol):
    assert data_expected.shape == data_me.shape
    total_count = len(data_expected.flatten())
    error = np.abs(data_expected - data_me)
    greater = np.greater(error, atol + np.abs(data_me) * rtol)
    loss_count = np.count_nonzero(greater)
    assert (
        loss_count / total_count
    ) < rtol, "\ndata_expected_std:{0}\ndata_me_error:{1}\nloss:{2}".format(
        data_expected[greater], data_me[greater], error[greater]
    )


def allclose_nparray(data_expected, data_me, rtol, atol, equal_nan=True):
    if np.any(np.isnan(data_expected)):
        assert np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan)
    elif not np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan):
        _count_unequal_element(data_expected, data_me, rtol, atol)
    else:
        assert True


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)


def generate_expect_forward_output(a, offset=0, axis1=0, axis2=1, dtype=None):
    return np.trace(a, offset, axis1, axis2, dtype)


def generate_expect_backward_v2_output(a, offset=0, axis1=0, axis2=1, dout=None):
    da = np.zeros_like(a)
    perm = []
    for i in range(a.ndim):
        if i != axis1 and i != axis2:
            perm.append(i)
    perm.append(axis1)
    perm.append(axis2)
    da = da.transpose(perm)
    min_size = min(da.shape[-1], da.shape[-2])
    row_st = 0
    col_st = 0
    diag_count = 0
    if offset < 0:
        row_st = -offset
        col_st = 0
        diag_count = min_size + offset
    else:
        row_st = 0
        col_st = offset
        diag_count = min_size - offset
    for i in range(diag_count):
        da[..., row_st + i, col_st + i] = dout
    rev_perm = np.arange(a.ndim)
    for i in range(a.ndim):
        rev_perm[perm[i]] = i
    da = da.transpose(rev_perm)
    return da


def generate_expect_backward_output(a):
    return np.eye(a.shape[0], a.shape[1], dtype=a.dtype)


@arg_mark(
    plat_marks=["platform_ascend", "cpu_linux", "cpu_windows", "cpu_macos"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK", "GE"])
def test_ops_trace_forward(mode):
    """
    Feature: numpy.trace
    Description: test function trace forward.
    Expectation: success
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O2")
    in_3d_np = generate_random_input((5, 5, 5), np.float32)
    output = trace_v2_forward_func(ms.Tensor(in_3d_np))
    expect = generate_expect_forward_output(in_3d_np)
    allclose_nparray(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    in_2d_np = generate_random_input((5, 5), np.float32)
    output = trace_forward_func(ms.Tensor(in_2d_np))
    expect = generate_expect_forward_output(in_2d_np)
    allclose_nparray(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    ## auto grad
    in_3d_np = generate_random_input((5, 5, 5), np.float32)
    dout = np.ones((5,), np.float32)
    grad = trace_v2_backward_func(ms.Tensor(in_3d_np))
    expect = generate_expect_backward_v2_output(
        in_3d_np, offset=0, axis1=0, axis2=1, dout=dout
    )
    allclose_nparray(grad.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    if mode == "pynative" or mode == "KBK":
        in_2d_np = generate_random_input((5, 5), np.float32)
        output = trace_forward_func(ms.Tensor(in_2d_np))
        expect = generate_expect_forward_output(in_2d_np)
        allclose_nparray(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)

        in_2d_np = generate_random_input((5, 5), np.float32)
        dout = np.ones((5,), np.float32)
        grad = trace_backward_func(ms.Tensor(in_2d_np))
        expect = generate_expect_backward_output(in_2d_np)
        allclose_nparray(grad.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    if mode == "GE":
        ms.context.set_context(jit_level="O0")

@arg_mark(
    plat_marks=["platform_ascend", "cpu_linux", "cpu_windows", "cpu_macos"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
def test_ops_trace_dynamic():
    """
    Feature: tensor.trace
    Description: test function trace forward with dynamic input.
    Expectation: success
    """
    A1 = generate_random_input((6, 5, 5), np.float32)
    offset1 = 0
    axis1 = 0
    axis2 = 1

    A2 = generate_random_input((2, 3, 6, 8), np.float32)
    offset2 = 1
    axis3 = -1
    axis4 = 0

    inputs1 = [ms.Tensor(A1), offset1, axis1, axis2]
    inputs2 = [ms.Tensor(A2), offset2, axis3, axis4]

    TEST_OP(
        trace_v2_forward_func, [inputs1, inputs2], "trace_v2", disable_yaml_check=True
    )

    B1 = generate_random_input((6, 6), np.float32)
    B2 = generate_random_input((3, 3), np.float32)

    inputs1 = [ms.Tensor(B1)]
    inputs2 = [ms.Tensor(B2)]

    TEST_OP(
        trace_forward_func,
        [inputs1, inputs2],
        "trace_ext",
        disable_mode=["GRAPH_MODE"],
        disable_input_check=True,
    )
