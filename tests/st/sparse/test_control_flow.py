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
"""smoke tests for Sparse control flow cases"""

import pytest

from mindspore import Tensor, nn, ops, context
from mindspore.common import dtype as mstype

from .sparse_utils import compare_csr, get_csr_tensor, csr_add


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_while_tensor_as_condition_forward_and_backward():
    """
    Feature: Test CSRTensor in while.
    Description: Test CSRTensor computation in while loop.
    Expectation: Success.
    """
    class Net(nn.Cell):

        def construct(self, x, y):
            out = y
            while x < 1:
                out = csr_add(out, out.values)
                x += 1
            return out

    x = Tensor(-2, dtype=mstype.int32)
    y = get_csr_tensor()
    # PYNATIVE MODE
    context.set_context(mode=context.PYNATIVE_MODE)
    csr1 = Net()(x, y)
    # GRAPH MODE
    context.set_context(mode=context.GRAPH_MODE)
    csr2 = Net()(x, y)
    compare_csr(csr1, csr2)
    # Test Grad Net
    grad_net = ops.GradOperation(get_all=True)(Net())
    grad_net(x, y)
