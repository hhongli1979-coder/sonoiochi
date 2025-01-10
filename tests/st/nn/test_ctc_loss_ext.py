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
from mindspore.ops.function.nn_func import ctc_loss_ext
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
def ctc_loss_ext_forward_func(logProbs_tensor, targets_tensor, inputLengths_tensor,
                             targetlengths_tensor, blank, reduction, zeroInfinity):
    return ctc_loss_ext(logProbs_tensor, targets_tensor, inputLengths_tensor,
                       targetlengths_tensor, blank, reduction, zeroInfinity)



@run_with_cell
def ctc_loss_ext_backward(logProbs_tensor, targets_tensor, inputLengths_tensor,
                             targetlengths_tensor, blank, reduction, zeroInfinity):
    grad_fn = ms.grad(ctc_loss_ext_forward_func)
    return grad_fn(logProbs_tensor, targets_tensor, inputLengths_tensor,
                       targetlengths_tensor, blank, reduction, zeroInfinity)

@arg_mark(
    plat_marks=["platform_ascend", "platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative","KBK"])
def test_ops_ctc_loss_ext(mode):
    """
    Feature: ops.ctc_loss_ext
    Description: Verify the result of ops.ctc_loss_ext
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
        # context.set_context(save_graphs=3, save_graphs_path="ir_test")

    expected_output = np.array([-378.1841, -407.4478])
    # Forward computation
    output = ctc_loss_ext_forward_func(inputs, targets, input_lengths,
                                            target_lengths, blank, reduction, zeroInfinity)
    allclose_nparray(output[0].asnumpy(), expected_output, 1e-4, 1e-4)

    # Backward computation
    expected_grad_input = np.array([
    [[ 0.0000e+00,  2.7183e+00,  7.3891e+00,  2.0086e+01],
     [-1.1106e+20,  1.4841e+02,  4.0343e+02,  1.0966e+03]],

    [[ 2.9806e+03,  8.1024e+03,  2.2026e+04,  5.9874e+04],
     [-7.4771e+17,  4.4241e+05,  1.2026e+06,  3.2690e+06]],

    [[ 8.8861e+06,  2.4155e+07,  6.5660e+07,  1.7848e+08],
     [-2.8682e+15,  1.3188e+09,  3.5849e+09,  9.7448e+09]],

    [[ 2.6489e+10,  7.2005e+10,  1.9573e+11,  5.3205e+11],
     [-6.4387e+12,  3.9313e+12,  1.0686e+13,  2.9049e+13]],

    [[ 7.8963e+13,  2.1464e+14,  5.8346e+14,  1.5860e+15],
     [ 4.3112e+15,  1.1719e+16,  3.1856e+16,  8.6593e+16]],

    [[ 2.3539e+17,  6.3984e+17,  1.7393e+18,  4.7278e+18],
     [ 1.2852e+19,  3.4934e+19,  9.4961e+19,  2.5813e+20]],

    [[ 7.0167e+20,  1.9073e+21,  5.1847e+21,  1.4093e+22],
     [ 3.8310e+22,  1.0414e+23,  2.8308e+23,  7.6948e+23]],

    [[ 2.0917e+24,  5.6857e+24,  1.5455e+25,  4.2012e+25],
     [ 1.1420e+26,  3.1043e+26,  8.4384e+26,  2.2938e+27]],

    [[ 6.2351e+27,  1.6949e+28,  4.6072e+28,  1.2524e+29],
     [ 3.4043e+29,  9.2538e+29,  2.5154e+30,  6.8377e+30]],

    [[ 1.8587e+31,  5.0524e+31,  1.3734e+32,  3.7332e+32],
     [ 1.0148e+33,  2.7585e+33,  7.4984e+33,  2.0383e+34]]
    ])
    grads = ctc_loss_ext_backward(inputs, targets, input_lengths,
                                            target_lengths, blank, reduction, zeroInfinity)
    allclose_nparray(grads.asnumpy(), expected_grad_input, 1e-4, 1e-4)

@arg_mark(
    plat_marks=["platform_ascend", "platform_ascend910b"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
def test_ops_ctc_loss_ext_scalar_dynamic():
    """
    Feature: Test ctc_loss_ext with dynamic shape in graph mode using TEST_OP.
    Description: call ops.ctc_loss_ext with valid input, dim, index, and value.
    Expectation: return the correct value.
    """
    t = 10
    c = 2
    n = 3
    s = 20
    s_min = 10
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

    t1 = 5
    c1 = 4
    n1 = 2
    s1 = 5
    s_min1 = 3
    arr1 = np.arange(t1 * n1 * c1).reshape((t1, n1, c1))
    inputs1 = Tensor(arr1, dtype=mstype.float32)
    input_lengths1 = np.full(shape=(n1), fill_value=t1)
    input_lengths1 = Tensor(input_lengths1, dtype=mstype.int64)
    target_lengths1 = np.full(shape=(n1), fill_value=s_min1)
    target_lengths1 = Tensor(target_lengths1, dtype=mstype.int64)
    arr1 = np.arange(n1 * s1).reshape((n1, s1))
    targets1 = Tensor(arr1, dtype=mstype.int64)
    blank1 = 0  # Typically 0 is used as the blank label
    reduction1 = "none"  # Compute mean loss across the batch
    zeroInfinity1 = False

    TEST_OP(
        ctc_loss_ext_forward_func,
        [[inputs, targets, input_lengths, target_lengths, blank, reduction, zeroInfinity],
        [inputs1, targets1, input_lengths1, target_lengths1, blank1, reduction1, zeroInfinity1]],
        "ctc_loss_ext",
        disable_mode=["GRAPH_MODE","PYNATIVE_MODE"],
        disable_input_check=True,
        # disable_resize=True,
        disable_grad=True,
        disable_yaml_check=True,
        # disable_tensor_dynamic_type='DYNAMIC_RANK',
        # disable_nontensor_dynamic_type='BOTH',
        dump_ir=True,
        debug_info=True
    )
