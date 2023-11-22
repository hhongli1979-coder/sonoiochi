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
import numpy as np
import pytest
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor, ops


class Net(nn.Cell):
    def construct(self, cost_matrix, maximize, dimension_limit):
        return ops.linear_sum_assignment(cost_matrix, maximize, dimension_limit)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('cost_matrix_type', [ms.float16, ms.float32, ms.float64])
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_linear_sum_assignment(cost_matrix_type, mode):
    """
    Feature: ops.linear_sum_assignment
    Description: Verify the result of linear_sum_assignment
    Expectation: success
    """
    ms.set_context(mode=mode)
    cost_matrix = ms.Tensor([[2, 3, 3], [3, 2, 3], [3, 3, 2]]).astype(cost_matrix_type)
    dimension_limit = ms.Tensor(2)
    maximize = ms.Tensor(False)
    net = Net()
    row_idx, col_idx = net(cost_matrix, maximize, dimension_limit)
    expect_row_idx = ms.Tensor([[0, 1, -1]], ms.int64)
    expect_col_idx = ms.Tensor([[0, 1, -1]], ms.int64)
    assert np.allclose(row_idx.asnumpy(), expect_row_idx.asnumpy())
    assert np.allclose(col_idx.asnumpy(), expect_col_idx.asnumpy())
