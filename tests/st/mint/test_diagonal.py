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
import numpy as np
import pytest
import mindspore as ms
from mindspore import mint, jit, JitConfig
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark


def diagonal_forward_func(x, offset=0, axis1=0, axis2=1):
    out = mint.diagonal(x, offset, axis1, axis2)
    return out


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mint_diagonal(mode):
    """
    Feature: mint.diagonal
    Description: Verify the result of diagonal
    Expectation: success
    """
    x = ms.Tensor([[0, 1], [2, 3]], ms.float32)
    expect_output = [0, 3]
    if mode == 'pynative':
        output = diagonal_forward_func(x)
    else:
        output = (jit(diagonal_forward_func, jit_config=JitConfig(jit_level="O0")))(x)
    assert np.allclose(output.asnumpy(), expect_output)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mint_diagonal_with_zero_shape(mode):
    """
    Feature: mint.diagonal
    Description: Verify the output of diagonal with zero shape
    Expectation: success
    """
    x = ms.Tensor([[[0, 1, 2, 3],
                    [4, 5, 6, 7],
                    [8, 9, 10, 11],
                    [12, 13, 14, 15]],
                   [[16, 17, 18, 19],
                    [20, 21, 22, 23],
                    [24, 25, 26, 27],
                    [28, 29, 30, 31]]], ms.float32)
    expect_output = []
    if mode == 'pynative':
        output = diagonal_forward_func(x, offset=4, axis1=0, axis2=1)
    else:
        output = (jit(diagonal_forward_func, jit_config=JitConfig(jit_level="O0")))(
            x, offset=4, axis1=0, axis2=1)
    assert output.shape == (4, 0)
    assert np.allclose(output.asnumpy(), expect_output)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_diagonal_dyn_shape():
    """
    Feature: mint.diagonal
    Description: Verify the output of diagonal with dyn shape
    Expectation: success
    """
    x1 = ms.Tensor([[[0, 1, 2, 3],
                     [4, 5, 6, 7],
                     [8, 9, 10, 11],
                     [12, 13, 14, 15]],
                    [[16, 17, 18, 19],
                     [20, 21, 22, 23],
                     [24, 25, 26, 27],
                     [28, 29, 30, 31]]], ms.float32)
    x2 = ms.Tensor([[[0, 1, 2],
                     [4, 5, 6],
                     [8, 9, 10]],
                    [[16, 17, 18],
                     [20, 21, 22],
                     [24, 25, 26]]], ms.float32)
    TEST_OP(diagonal_forward_func, [[x1, 4, 0, 1], [x2, 0, 0, 1]], 'diagonal',
            disable_input_check=True, disable_mode=['GRAPH_MODE'], disable_grad=True)
