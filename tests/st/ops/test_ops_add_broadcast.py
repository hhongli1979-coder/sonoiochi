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

import mindspore as ms
from mindspore import ops, JitConfig
from mindspore.nn import Cell
from mindspore.ops.extend import add
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP




def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)



@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
def test_add_dynamic_shape_testop():
    """
    Feature: Test add with dynamic shape in graph mode using TEST_OP.
    Description: call ops.add with valid input and index.
    Expectation: return the correct value.
    """


    x1 = generate_random_input((3, 4, 5), np.float32)
    target1 = generate_random_input((3, 1, 5), np.float32)
    x2 = generate_random_input((3, 7, 1, 3), np.float32)
    target2 = generate_random_input((1, 8, 1), np.float32)

    TEST_OP(ops.add, [[ms.Tensor(x1), ms.Tensor(target1)], 
                                   [ms.Tensor(x2), ms.Tensor(target2)
                                ]], 'add', disable_mode=['GRAPH_MODE'], disable_input_check=True)
