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
import torch
import torch.nn.functional as F

import mindspore as ms
from mindspore import Tensor, context
from mindspore import dtype as mstype
from mindspore.ops.function.nn_func import ctc_loss_v2
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark
from tests.st.utils.test_utils import run_with_cell

def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)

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
def ctc_loss_v2_forward_func(logProbs_tensor, targets_tensor, inputLengths_tensor,
                             targetlengths_tensor, blank, reduction, zeroInfinity):
    return ctc_loss_v2(logProbs_tensor, targets_tensor, inputLengths_tensor,
                       targetlengths_tensor, blank, reduction, zeroInfinity)

@run_with_cell
def ctc_loss_v2_backward(logProbs_tensor, targets_tensor, inputLengths_tensor,
                             targetlengths_tensor, blank, reduction, zeroInfinity):
    grad_fn = ms.grad(ctc_loss_v2_forward_func)
    return grad_fn(logProbs_tensor, targets_tensor, inputLengths_tensor,
                       targetlengths_tensor, blank, reduction, zeroInfinity)

@arg_mark(
    plat_marks=["platform_ascend", "platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ops_ctc_loss_v2(mode):
    """
    Feature: ops.ctc_loss_v2
    Description: Verify the result of ops.ctc_loss_v2
    Expectation: success
    """
    t = 10
    c = 4
    n = 2
    s = 5
    s_min = 3
    arr = np.arange(t * n * c).reshape((t, n, c))
    inputs = Tensor(arr, dtype=mstype.float32)
    input_lengths = np.full(shape=(n), fill_value=t)
    input_lengths = Tensor(input_lengths, dtype=mstype.int64)
    target_lengths = np.full(shape=(n), fill_value=s_min)
    target_lengths = Tensor(target_lengths, dtype=mstype.int64)
    arr = np.arange(n * s).reshape((n, s))
    targets = Tensor(arr, dtype=mstype.int64)
    blank = 0  # Typically 0 is used as the blank label
    reduction = "none"  # Compute mean loss across the batch
    zeroInfinity = False

    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == "KBK":
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        context.set_context(save_graphs=3, save_graphs_path="ir_test")

    expected_output = np.array([-378.18414, -407.44775])
    # Forward computation
    output = ctc_loss_v2_forward_func(inputs, targets, input_lengths,
                                            target_lengths, blank, reduction, zeroInfinity)
    allclose_nparray(output[0].asnumpy(), expected_output, 1e-4, 1e-4)

    # # Backward computation
    # grads = ctc_loss_v2_backward(logProbs_tensor, targets_tensor, inputLengths_tensor,
    #                                    targetlengths_tensor, blank, reduction, zeroInfinity)
    # allclose_nparray(grads.asnumpy(), expected_grad_input, 1e-4, 1e-4)

# @arg_mark(
#     plat_marks=["platform_ascend", "platform_ascend910b"],
#     level_mark="level1",
#     card_mark="onecard",
#     essential_mark="unessential",
# )
# def test_ops_ctc_loss_v2_scalar_dynamic():
#     """
#     Feature: Test ctc_loss_v2 with dynamic shape in graph mode using TEST_OP.
#     Description: call ops.ctc_loss_v2 with valid input, dim, index, and value.
#     Expectation: return the correct value.
#     """
#     x1 = Tensor(np.arange(25).reshape(5, 5), dtype=ms.float32)
#     dim1 = 0
#     index1 = Tensor(np.array([0, 1]).astype(np.int64))
#     value1 = 10.0

#     x2 = Tensor(np.arange(24).reshape(4, 6), dtype=ms.float32)
#     dim2 = 0  # Choose a random dim to fill
#     index2 = Tensor(np.array([0, 1]).astype(np.int64))
#     value2 = 0.0

#     TEST_OP(
#         ctc_loss_v2,
#         [[Tensor(x1), dim1, index1, value1], [Tensor(x2), dim2, index2, value2]],
#         "ctc_loss_v2",
#         disable_mode=["GRAPH_MODE", "GRAPH_MODE_O0"],
#         disable_input_check=True,
#         disable_grad=True,
#     )
