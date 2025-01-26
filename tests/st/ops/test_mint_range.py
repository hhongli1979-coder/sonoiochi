# Copyright 2022-2025 Huawei Technologies Co., Ltd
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
import torch
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark
from tests.st.utils.test_utils import run_with_cell

import mindspore as ms
from mindspore import context, mint


def _count_unequal_element(data_expected, data_me, rtol, atol):
    assert data_expected.shape == data_me.shape
    total_count = len(data_expected.flatten())
    error = np.abs(data_expected - data_me)
    greater = np.greater(error, atol + np.abs(data_me) * rtol)
    loss_count = np.count_nonzero(greater)
    assert (loss_count / total_count) < rtol, \
        "\ndata_expected_std:{0}\ndata_me_error:{1}\nloss:{2}". \
            format(data_expected[greater], data_me[greater], error[greater])


def allclose_nparray(data_expected, data_me, rtol, atol, equal_nan=True):
    if np.any(np.isnan(data_expected)):
        assert np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan)
    elif not np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan):
        _count_unequal_element(data_expected, data_me, rtol, atol)
    else:
        assert True


@run_with_cell
def range_forward(start=0, end=None, step=1, *, dtype=None):
    return mint.range(start, end, step, dtype=dtype)


@arg_mark(
    plat_marks=["platform_ascend", "platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ops_index_fill_scalar(mode):
    """
    Feature: ops.index_fill_scalar
    Description: Verify the result of ops.index_fill_scalar with scalar value
    Expectation: success
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == "KBK":
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    start = 1
    end = 6.2
    step = 1.2

    expected_output = np.array(torch.range(1, 6.2, 1.2))

    # Forward computation
    output = range_forward(start, end, step)
    print("here is the output")
    print(output)
    allclose_nparray(output.asnumpy(), expected_output, 1e-4, 1e-4)


@arg_mark(
    plat_marks=["platform_ascend", "platform_ascend910b"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
def test_forward_dynamic_shape():
    """
    Feature: mint.range
    Description: Verify the result of range forward with dynamic shape
    Expectation: success
    """
    start1 = 1.5
    end1 = 6.3
    step1 = 1.5

    start2 = 1.0
    end2 = 2.0
    step2 = 1.0

    TEST_OP(
        range_forward,
        [[start1, end1, step1],
         [start2, end2, step2]],
        "range_ext",
        disable_mode=["GRAPH_MODE", "GRAPH_MODE_O0"],
        disable_input_check=True,
        disable_grad=True,
        disable_yaml_check=True,
    )
