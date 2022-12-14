# Copyright 2022 Huawei Technologies Co., Ltd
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
"""smoke tests for SparseMatrixZeros"""

import pytest
from mindspore import Tensor, context
from mindspore.common import dtype as mstype
from mindspore.ops.function import csr_zeros


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_function_csr_zeros():
    """
    Feature: Test function csr_zeros.
    Description: Test CSRTensor zeros.
    Expectation: Success.
    """
    context.set_context(mode=context.GRAPH_MODE)
    shape = (1, 1)
    out = csr_zeros(Tensor(shape), dtype=mstype.int32)
    assert out.shape == shape
