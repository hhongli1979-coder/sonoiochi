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
import os
from functools import reduce
import numpy as np
import pytest

import mindspore as ms
from mindspore import ops
from mindspore.ops.auto_generate import DropoutExt
from mindspore.ops.extend import dropout_ext
from mindspore.nn import Cell
from tests.st.utils import test_utils

ms.context.set_context(device_target="Ascend")


def generate_random_input(shape, dtype):
    return np.random.random(shape).astype(dtype)


@test_utils.run_with_cell
def dropout_forward_func(x, p=0.4):
    return dropout_ext(x, p)


@test_utils.run_with_cell
def dropout_backward_func(x, p=0.4):
    return ops.grad(dropout_forward_func, (0))(x, p)


def compare_output(x, p, output):
    # check output
    keep_prob = 1 - p
    output_np = output.asnumpy()
    elem_count = x.size
    nonzero_count = np.count_nonzero(output_np)
    assert (elem_count * (keep_prob - 0.1)) < nonzero_count < (elem_count * (keep_prob + 0.1))
    output_sum = np.sum(output_np)
    x_sum = np.sum(x)
    assert abs(output_sum - x_sum) / x_sum < 0.1


def compare_grad(x, p, grad):
    # check grad
    keep_prob = 1 - p
    grad_np = grad.asnumpy()
    elem_count = x.size
    nonzero_count = np.count_nonzero(grad_np)
    assert (elem_count * (keep_prob - 0.1)) < nonzero_count < (elem_count * (keep_prob + 0.1))
    grad_sum = np.sum(grad_np)
    np.testing.assert_allclose(grad_sum * keep_prob, nonzero_count, rtol=1e-3)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_dropout_forward(context_mode):
    """
    Feature: pyboost function.
    Description: test function dropout forward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((128, 128), np.float32)
    p = 0.4
    output = dropout_forward_func(ms.Tensor(x), p)
    compare_output(x, p, output)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_dropout_backward(context_mode):
    """
    Feature: pyboost function.
    Description: test function dropout backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((128, 128), np.float32)
    p = 0.4
    grad = dropout_backward_func(ms.Tensor(x), p)
    compare_grad(x, p, grad)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_dropout_forward_dynamic_shape(context_mode):
    """
    Feature: pyboost function.
    Description: test function dropout forward with dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
    p = 0.4
    test_cell = test_utils.to_cell_obj(dropout_forward_func)
    test_cell.set_inputs(x_dyn)
    x1 = generate_random_input((128, 256), np.float32)
    output = test_cell(ms.Tensor(x1))
    compare_output(x1, p, output)
    x2 = generate_random_input((256, 128), np.float32)
    output = test_cell(ms.Tensor(x2))
    compare_output(x2, p, output)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_dropout_forward_dynamic_rank(context_mode):
    """
    Feature: pyboost function.
    Description: test function dropout forward with dynamic rank.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    p = 0.4
    test_cell = test_utils.to_cell_obj(dropout_forward_func)
    test_cell.set_inputs(x_dyn)
    x1 = generate_random_input((16, 16, 16, 16), np.float32)
    output = test_cell(ms.Tensor(x1))
    compare_output(x1, p, output)
    x2 = generate_random_input((128, 128), np.float32)
    output = test_cell(ms.Tensor(x2))
    compare_output(x2, p, output)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_dropout_backward_dynamic_shape(context_mode):
    """
    Feature: pyboost function.
    Description: test function dropout backward with dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
    p = 0.4
    test_cell = test_utils.to_cell_obj(dropout_backward_func)
    test_cell.set_inputs(x_dyn)
    x1 = generate_random_input((256, 128), np.float32)
    grad = test_cell(ms.Tensor(x1))
    compare_grad(x1, p, grad)

    x2 = generate_random_input((128, 256), np.float32)
    grad = test_cell(ms.Tensor(x2))
    compare_grad(x2, p, grad)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_dropout_backward_dynamic_rank(context_mode):
    """
    Feature: pyboost function.
    Description: test function dropout backward with dynamic rank.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    p = 0.4
    test_cell = test_utils.to_cell_obj(dropout_backward_func)
    test_cell.set_inputs(x_dyn)
    x1 = generate_random_input((128, 128), np.float32)
    grad = test_cell(ms.Tensor(x1))
    compare_grad(x1, p, grad)

    x2 = generate_random_input((16, 16, 16, 16), np.float32)
    grad = test_cell(ms.Tensor(x2))
    compare_grad(x2, p, grad)


class DropoutExtCell(Cell):
    def __init__(self):
        super().__init__()
        self.DropoutExt = DropoutExt

    def construct(self, x, keep_prob):
        return self.DropoutExt(keep_prob)(x)

def compare_func(x, keep_prob, output, mask):
    device_target = ms.context.get_context("device_target")
    if device_target != "Ascend":
        # check output
        output_np = output.asnumpy()
        elem_count = x.size
        nonzero_count = np.count_nonzero(output_np)
        assert (elem_count * (keep_prob - 0.1)) < nonzero_count < (elem_count * (keep_prob + 0.1))
        output_sum = np.sum(output_np)
        x_sum = np.sum(x)
        assert abs(output_sum - x_sum) / x_sum < 0.1
        # check mask
        mask_np = mask.asnumpy()
        mask_sum = np.sum(mask_np)
        assert np.count_nonzero(mask_np) == nonzero_count
        assert abs(mask_sum - nonzero_count) / nonzero_count < 0.1
    else:
        # check output
        output_np = output.asnumpy()
        elem_count = x.size
        nonzero_count = np.count_nonzero(output_np)
        assert (elem_count * (keep_prob - 0.1)) < nonzero_count < (elem_count * (keep_prob + 0.1))
        output_sum = np.sum(output_np)
        x_sum = np.sum(x)
        assert abs(output_sum - x_sum) / x_sum < 0.1
        # check mask
        assert len(mask.shape) == 1
        assert np.ceil(reduce(lambda a, b: a * b, x.shape) / 128) * 16 == mask.shape[0]


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_forward(context_mode):
    """
    Feature: ops.DropoutExt
    Description: forward
    Expectation: success
    """
    os.environ["GRAPH_OP_RUN"] = "1"
    ms.context.set_context(mode=context_mode)

    dropout_cell = DropoutExtCell()

    x = np.array(np.random.random((128, 128)), np.float32)
    keep_prob = 0.4

    output, mask = dropout_cell(ms.tensor(x), keep_prob)
    compare_func(x, keep_prob, output, mask)

    dropout_cell.set_inputs(ms.tensor(shape=[None, None], dtype=ms.float32), ms.mutable(keep_prob))

    x = np.array(np.random.random((256, 128)), np.float32)

    output, mask = dropout_cell(ms.tensor(x), keep_prob)
    compare_func(x, keep_prob, output, mask)

    x = np.array(np.random.random((128, 256)), np.float32)

    output, mask = dropout_cell(ms.tensor(x), keep_prob)
    compare_func(x, keep_prob, output, mask)

    dropout_cell.set_inputs(ms.tensor(shape=None, dtype=ms.float32), ms.mutable(keep_prob))

    x = np.array(np.random.random((128, 128, 128)), np.float32)

    output, mask = dropout_cell(ms.tensor(x), keep_prob)
    compare_func(x, keep_prob, output, mask)

    x = np.array(np.random.random((16, 16, 16, 16)), np.float32)

    output, mask = dropout_cell(ms.tensor(x), keep_prob)
    compare_func(x, keep_prob, output, mask)
    del os.environ["GRAPH_OP_RUN"]


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_bf16(context_mode):
    """
    Feature: ops.dropout
    Description: bf16
    Expectation: success
    """
    device_target = ms.context.get_context("device_target")
    if device_target == "Ascend":
        os.environ["GRAPH_OP_RUN"] = "1"
        ms.context.set_context(mode=context_mode)

        dropout_cell = DropoutExtCell()

        x = np.array(np.random.random((128, 128)), np.float32)
        keep_prob = 0.4

        output, mask = dropout_cell(ms.tensor(x, ms.bfloat16), keep_prob)
        compare_func(x, keep_prob, output.float(), mask.float())

        del os.environ["GRAPH_OP_RUN"]
