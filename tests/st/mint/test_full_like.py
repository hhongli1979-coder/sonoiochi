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
import pytest
import numpy as np
import mindspore as ms
from mindspore.common import dtype as mstype
from mindspore import mint, Tensor, jit, JitConfig, nn
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark


def full_like_forward_func(x, fill_value, dtype=None):
    y = mint.full_like(x, fill_value, dtype=dtype)
    return y


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_full_like_normal(mode):
    """
    Feature: mint.full_like
    Description: Verify the result of mint.full_like
    Expectation: success
    """
    ms.set_context(mode=mode)
    if mode == ms.GRAPH_MODE:
        ms.context.set_context(jit_level='O0')
    x = Tensor([[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]], dtype=mstype.int32)
    fill_value = 11
    dtype = mstype.float32
    out = full_like_forward_func(x, fill_value, dtype=dtype)
    expect_out = np.array([[[11, 11, 11, 11], [11, 11, 11, 11], [11, 11, 11, 11]]], dtype=np.float32)
    assert np.allclose(out.asnumpy(), expect_out)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_full_like_dynamic_shape():
    """
    Feature: Test full_like with dynamic shape in graph mode.
    Description: call mint.full_like with valid input and index.
    Expectation: return the correct value.
    """
    tensor1 = Tensor(np.arange(6).reshape(2, 3), dtype=mstype.int32)
    tensor2 = Tensor(np.arange(24).reshape(2, 3, 4), dtype=mstype.int32)
    fill_value1 = 2
    fill_value2 = 3
    dtype1 = mstype.float16
    dtype2 = mstype.float32

    TEST_OP(full_like_forward_func, [[tensor1, fill_value1, dtype1],
                                     [tensor2, fill_value2, dtype2]],
                                     '', disable_yaml_check=True, disable_grad=True)
