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
from tests.mark_utils import arg_mark
from tests.st.utils import test_utils
from tests.st.common.multi_process_actuator import run_cases_multi_process
import mindspore as ms
from mindspore import ops
from mindspore.ops import log
from mindspore.mint import log1p
from mindspore.mint.special import log1p as special_log1p


def generate_random_input(shape, dtype):
    return np.random.randint(1, 10, size=shape).astype(dtype)


def generate_expect_forward_output(x):
    return np.log(x)


def generate_expect_backward_output(x):
    return np.reciprocal(x)


@test_utils.run_with_cell
def log_forward_func(x):
    return log(x)


def generate_random_input_1p(shape, dtype):
    # value must be greater than -1
    return np.random.rand(*shape).astype(dtype)


def log1p_expect_forward_func(x):
    return np.log1p(x)


@test_utils.run_with_cell
def log1p_forward_func(x):
    return log1p(x)


@test_utils.run_with_cell
def log1p_special_forward_func(x):
    return special_log1p(x)

@test_utils.run_with_cell
def log1p_backward_func(x):
    return ms.grad(log1p_forward_func, (0))(x)


@test_utils.run_with_cell
def log1p_vmap_func(x):
    return ops.vmap(log1p_forward_func)(x)


def ops_log_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function log forward and backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((2, 3, 4, 5), np.float32)
    output = log_forward_func(ms.Tensor(x))
    expect = generate_expect_forward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)


@test_utils.run_test_with_On
def ops_log1p_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function log1p forward and backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    # forward
    x = generate_random_input_1p((2, 3, 4, 5), np.float32)
    output_f = log1p_forward_func(ms.Tensor(x))
    output_f_special = log1p_special_forward_func(ms.Tensor(x))
    expect_f = log1p_expect_forward_func(x)
    np.testing.assert_allclose(output_f.asnumpy(), expect_f, rtol=1e-3)
    np.testing.assert_allclose(output_f_special.asnumpy(), expect_f, rtol=1e-3, atol=1e-3)

    # backward
    x2 = np.random.rand(2, 3, 4, 5).astype(np.float32)
    output_b = log1p_backward_func(ms.Tensor(x2))
    expect_b = np.reciprocal(x2 + 1)
    np.testing.assert_allclose(output_b.asnumpy(), expect_b, rtol=1e-3, atol=1e-3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_ops_log_normal():
    """
    Feature: pyboost function.
    Description: test function log1p hand log forward and backward.
    Expectation: expect correct result.
    """
    testcase_list = []
    for param in [ms.GRAPH_MODE, ms.PYNATIVE_MODE]:
        testcase_list.append((ops_log_normal, param))
        # for func in [ops_log_normal, ops_log1p_normal]:
        #     testcase_list.append((func, param))
    run_cases_multi_process(testcase_list)
