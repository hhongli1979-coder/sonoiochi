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
from mindspore import mint
from tests.st.utils import test_utils
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark


@test_utils.run_with_cell
def slogdet_forward_func(A):
    return mint.slogdet(A)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_mint_slogdet_normal(mode):
    """
    Feature: mint.slogdet
    Description: Verify the result of mint.slogdet
    Expectation: success
    """
    ms.context.set_context(mode=mode)
    if mode == ms.GRAPH_MODE:
        ms.context.set_context(jit_level='O0')
    A = ms.Tensor([[-1.8297, -0.8474, 1.0292], [-1.2167, 0.5574, -0.6753], [-0.6702, 0.2276, 1.2421]])
    output = slogdet_forward_func(A)
    expect_output0 = np.array(-1, dtype=np.float32)
    expect_output1 = np.array(1.13549, dtype=np.float32)
    assert np.allclose(output[0].asnumpy(), expect_output0)
    assert np.allclose(output[1].asnumpy(), expect_output1)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_mint_slogdet_complex(mode):
    """
    Feature: slogdet
    Description: Verify the result of slogdet
    Expectation: success
    """
    ms.context.set_context(mode=mode)
    if mode == ms.GRAPH_MODE:
        ms.context.set_context(jit_level='O0')
    A = ms.Tensor([[-1.5 + 7.8j, 3 + 5.75j, 2 + 2.4j],
                   [-6.4 + 485.4j, 45 + 3.14j, 45 + 453j],
                   [-3.5 + 5.8j, 63 + 12.75j, -5 + 6.4j]], dtype=ms.complex64)
    output = slogdet_forward_func(A)
    expect_output0 = np.array(0.749919 + 0.66153j, dtype=complex)
    expect_output1 = np.array(12.0614 + 0j, dtype=complex)
    assert np.allclose(output[0].asnumpy(), expect_output0)
    assert np.allclose(output[1].asnumpy(), expect_output1)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_mint_slogdet_dynamic():
    """
    Feature: Test slogdet with dynamic shape in graph mode using TEST_OP.
    Description: call mint.slogdet.
    Expectation: return the correct value.
    """
    A1 = ms.Tensor([[-1.8297, -0.8474, 1.0292], [-1.2167, 0.5574, -0.6753], [-0.6702, 0.2276, 1.2421]])
    A2 = ms.Tensor([[[-1.8297, -0.8474], [-1.2167, 0.5574]], [[-1.8297, -0.8474], [-1.2167, 0.5574]]])

    TEST_OP(slogdet_forward_func, [[ms.Tensor(A1)], [ms.Tensor(A2)]], "log_matrix_determinant", disable_grad=True,
            disable_mode=["GRAPH_MODE"])
