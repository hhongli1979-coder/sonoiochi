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
import numpy as np
import pytest
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
from mindspore import ops
ms.set_context(mode=ms.PYNATIVE_MODE)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_gather_single_op():
    """
    Feature: gather
    Description: Verify the result of gather
    Expectation: success
    """

    class Net(nn.Cell):
        def construct(self, x):
            return x[1]

    input = Tensor(np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]), ms.float32)
    net = Net()
    output = net(input)
    expect_output = np.array([[7, 8, 9], [10, 11, 12]], dtype=np.float32)
    np.testing.assert_array_equal(output.asnumpy(), expect_output)
    grad_op = ops.GradOperation(get_all=True, get_by_list=False, sens_param=False)
    grad = grad_op(net)(input)
    expect_grad = np.array([[[0, 0, 0], [0, 0, 0]], [[1, 1, 1], [1, 1, 1]]]).astype(np.float32)
    assert np.allclose(grad[0].asnumpy(), expect_grad, 0.00001, 0.00001)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_gather_multiple_op():
    """
    Feature: gather
    Description: Verify the result of gather
    Expectation: success
    """

    class Net(nn.Cell):
        def construct(self, x):
            y = x[1]
            temp = (y + 1) * 2
            return temp[0][0]

    input = Tensor(np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]), ms.float32)
    net = Net()
    output = net(input)
    np.testing.assert_array_equal(output.asnumpy(), 16)
    grad_op = ops.GradOperation(get_all=True, get_by_list=False, sens_param=False)
    grad = grad_op(net)(input)
    expect_grad = np.array([[[0, 0, 0], [0, 0, 0]], [[2, 0, 0], [0, 0, 0]]]).astype(np.float32)
    assert np.allclose(grad[0].asnumpy(), expect_grad, 0.00001, 0.00001)


