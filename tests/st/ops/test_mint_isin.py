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
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark
from mindspore import Tensor, context
from mindspore import mint
from mindspore.device_context.cpu.op_tuning import threads_num


@test_utils.run_with_cell
def isin_forward_func(elements, test_elements, assume_unique, invert):
    return mint.isin(elements, test_elements,
                     assume_unique=assume_unique, invert=invert)


def set_mode(mode):
    """
    set mode
    """
    if mode == "KBK":
        context.set_context(mode=context.GRAPH_MODE, jit_config={"jit_level": "O0"})
    else:
        context.set_context(mode=context.PYNATIVE_MODE)


def generate_scalar_tensor_inputs_and_expect_results(shape, assume_unique, invert):
    elements = np.random.randn()
    test_elements = np.random.randn(*shape).astype(np.float32)
    expect = np.isin(elements, test_elements, assume_unique, invert)
    return [elements, Tensor(test_elements), assume_unique, invert, expect]


def generate_tensor_scalar_inputs_and_expect_results(shape, assume_unique, invert):
    elements = np.random.randint(1, 10, size=shape)
    test_elements = np.random.randint(1, 10)
    expect = np.isin(elements, test_elements, assume_unique, invert)
    return [Tensor(elements), test_elements, assume_unique, invert, expect]


def generate_tensor_tensor_inputs_and_expect_results(shape0, shape1, assume_unique, invert):
    elements = np.random.randn(*shape0).astype(np.float32)
    test_elements = np.random.randn(*shape1).astype(np.float32)
    expect = np.isin(elements, test_elements, assume_unique, invert)
    return [Tensor(elements), Tensor(test_elements), assume_unique, invert, expect]


@pytest.mark.parametrize("mode", ["KBK", "PYBOOST"])
def test_isin(mode):
    """
    Feature: mint.isin
    Description: test for mint.isin
    Expectation: expect correct result.
    """
    set_mode(mode)

    scalar_tensor_case = generate_scalar_tensor_inputs_and_expect_results((2, 2), False, True)
    out = isin_forward_func(*(scalar_tensor_case[:-1]))
    assert np.allclose(out.asnumpy(), scalar_tensor_case[-1], 0, 0)

    tensor_scalar_case = generate_tensor_scalar_inputs_and_expect_results((1, 2, 3, 4), True, False)
    out = isin_forward_func(*(tensor_scalar_case[:-1]))
    assert np.allclose(out.asnumpy(), tensor_scalar_case[-1], 0, 0)

    if mode == "KBK":
        return
    tensor_tensor_case = generate_tensor_tensor_inputs_and_expect_results((1, 3, 6), (3, 1, 4, 5), False, False)
    out = isin_forward_func(*(tensor_tensor_case[:-1]))
    assert np.allclose(out.asnumpy(), tensor_tensor_case[-1], 0, 0)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
def test_isin_dynamic():
    """
    Feature: Ops
    Description: test mint.isin dynamic_shape
    Expectation: expect correct result.
    """
    threads_num(1)

    # tensor scalar cases
    TEST_OP(
        isin_forward_func,
        [generate_tensor_scalar_inputs_and_expect_results((2, 2), False, True)[:-1],
         generate_tensor_scalar_inputs_and_expect_results((2, 2, 4), True, False)[:-1]],
        "isin",
        disable_mode=[
            "GRAPH_MODE",
        ],
        disable_yaml_check=True
    )

    # tensor tensor cases
    TEST_OP(
        isin_forward_func,
        [generate_scalar_tensor_inputs_and_expect_results((4, 3), False, True)[:-1],
         generate_scalar_tensor_inputs_and_expect_results((3, 2, 4), True, False)[:-1]],
        "isin",
        disable_mode=[
            "GRAPH_MODE",
        ],
        disable_yaml_check=True
    )

    # tensor tensor cases
    TEST_OP(
        isin_forward_func,
        [generate_tensor_tensor_inputs_and_expect_results((4, 3), (10, 20), False, False)[:-1],
         generate_tensor_tensor_inputs_and_expect_results((3, 2, 4), (3, 2, 4, 5), True, True)[:-1]],
        "isin",
        disable_mode=[
            "GRAPH_MODE", "GRAPH_MODE_O0"
        ],
        disable_yaml_check=True
    )
