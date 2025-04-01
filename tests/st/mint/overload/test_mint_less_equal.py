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
from mindspore import Tensor, mint

import tests.st.utils.test_utils as test_utils
from tests.mark_utils import arg_mark
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype), np.random.randn(*shape).astype(dtype)


@test_utils.run_with_cell
def less_equal_forward_func(x, other):
    return mint.less_equal(x, other)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_less_equal_normal(mode):
    """
    Feature: pyboost function.
    Description: test function less_equal forward.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode, jit_config={"jit_level": "O0"})

    x = Tensor(np.array([1, 2, 3]), ms.int32)
    other1 = Tensor(np.array([1, 1, 4]), ms.int32)
    output = less_equal_forward_func(x, other1)
    expect_output = Tensor([True, False, True])
    assert np.allclose(output.asnumpy(), expect_output.asnumpy())
    other2 = 2
    output2 = less_equal_forward_func(x, other2)
    expect_output2 = Tensor([True, True, False])
    assert np.allclose(output2.asnumpy(), expect_output2.asnumpy())


@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b'],
          level_mark='level0', card_mark='onecard', essential_mark='unessential')
def test_ops_less_equal_forward_dynamic_shape():
    """
    Feature: pyboost function.
    Description: test function less_equal forward with dynamic shape.
    Expectation: expect correct result.
    """
    x, other1 = generate_random_input((8, 5, 4, 6), np.float16)
    x = ms.Tensor(x, dtype=ms.float16)
    other1 = ms.Tensor(other1, dtype=ms.float16)
    input2, other2 = generate_random_input((2, 3, 4), np.float16)
    input2 = ms.Tensor(input2, dtype=ms.float16)
    other2 = ms.Tensor(other2, dtype=ms.float16)
    TEST_OP(less_equal_forward_func, [[x, other1], [input2, other2]], '',
            disable_yaml_check=True, disable_mode=['GRAPH_MODE'])
    other3 = 1
    other4 = 2
    TEST_OP(less_equal_forward_func, [[x, other3], [input2, other4]], '',
            disable_yaml_check=True, disable_mode=['GRAPH_MODE'])
