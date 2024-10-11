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
import pytest
import numpy as np
import mindspore as ms
from mindspore import Tensor, mint
from tests.mark_utils import arg_mark
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)


def std_forward_func(x, axis=None, correction=1, keep_dims=False):
    return mint.std(x, axis, correction, keep_dims)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level2', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_mint_std(mode):
    """
    Feature: mint.std
    Description: Verify the result of std on Ascend and CPU
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = Tensor([[[-4, -6, -5, 8],
                 [3, 2, -7, 0],
                 [7, -4, -3, 8]],
                [[-7, -7, -4, -5],
                 [-6, -7, 6, -2],
                 [-2, -7, 8, -8.]]])
    output = mint.std(x, axis=0, correction=1, keep_dims=True)
    expect_output = [[[2.12132025e+00, 7.07106769e-01, 7.07106769e-01, 9.19238853e+00],
                      [6.36396122e+00, 6.36396122e+00, 9.19238853e+00, 1.41421354e+00],
                      [6.36396122e+00, 2.12132025e+00, 7.77817440e+00, 1.13137083e+01]]]
    assert np.allclose(output.asnumpy(), expect_output)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_std_dynamic_shape():
    """
    Feature: Test log_softmax with dynamic shape in graph mode.
    Description: call mint.log_softmax with valid input and index.
    Expectation: return the correct value.
    """
    x1 = ms.Tensor(generate_random_input((2, 3), np.float32))
    axis1 = 0
    correction1 = 1
    keep_dims1 = False
    x2 = ms.Tensor(generate_random_input((2, 3, 4), np.float32))
    axis2 = 1
    correction2 = 2
    keep_dims2 = True
    TEST_OP(std_forward_func, [[x1, axis1, correction1, keep_dims1], [x2, axis2, correction2, keep_dims2]], '',
            disable_yaml_check=True, disable_grad=True, disable_mode=['GRAPH_MODE'])
