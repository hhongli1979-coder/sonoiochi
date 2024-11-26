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
from tests.mark_utils import arg_mark
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.st.utils import test_utils


class Net(nn.Cell):
    def construct(self, x, axis, index):
        return x.index_select(axis, index)


@test_utils.run_with_cell
def index_select_forward_func(x, axis, index):
    return x.index_select(axis, index)

def generate_random_input(shape, dtype):
    return np.random.random(shape).astype(dtype)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_index_select(mode):
    """
    Feature: tensor.index_select
    Description: Verify the result of tensor.index_select.
    Expectation: success
    """
    ms.set_context(mode=mode, jit_config={"jit_level": "O0"})
    if mode == ms.GRAPH_MODE:
        ms.set_context(jit_config={"jit_level": "O0"})
    net = Net()
    x = Tensor(np.arange(16).astype(np.float32).reshape(2, 2, 4))
    index = Tensor([0, ], ms.int32)
    output_x = net(x, 1, index)
    expect_output = Tensor([[[0, 1, 2, 3]], [[8, 9, 10, 11]]], ms.int32)
    assert np.allclose(output_x.asnumpy(), expect_output.asnumpy())


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_tensor_index_select_dynamic():
    """
    Feature: Test index_select op.
    Description: Test index_select dynamic shape.
    Expectation: the result match with expected result.
    """
    input1 = ms.Tensor(generate_random_input((2, 2, 3, 4), np.float32))
    axis1 = 2
    index1 = ms.Tensor(np.array([0, 1, 2, 1, 2]).astype(np.int64))
    input2 = ms.Tensor(generate_random_input((3, 4, 5), np.float32))
    axis2 = 2
    index2 = ms.Tensor(np.array([0, 1, 2, 1, 2, 3]).astype(np.int64))

    TEST_OP(index_select_forward_func, [[input1, axis1, index1], [input2, axis2, index2]], 'index_select',
            disable_input_check=True, disable_mode=['GRAPH_MODE'])
