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
def test_copy_with_slice():
    """
    Feature: transpose
    Description: Verify the result of transpose
    Expectation: success
    """

    copy_with_slice = ops.operations._inner_ops.CopyWithSlice()
    input_perm = (0, 2, 1)

    # 1.Contiguous to Contiguous
    input_a = Tensor(np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]), ms.float32)
    input_b = Tensor(np.array([[[13, 14, 15], [16, 17, 18]], [[19, 20, 21], [22, 23, 24]]]), ms.float32)
    copy_with_slice(input_b, input_a)
    expect_output = np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]).astype(np.float32)
    np.testing.assert_array_equal(input_b.asnumpy(), expect_output)

    # 2.Discontinuous to Contiguous
    input_a = Tensor(np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]), ms.float32)
    input_b = Tensor(np.array([[[13, 14], [15, 16], [17, 18]], [[19, 20], [21, 22], [23, 24]]]), ms.float32)
    dis_ctg_a = ops.transpose(input_a, input_perm)
    copy_with_slice(input_b, dis_ctg_a)
    expect_output = np.array([[[1, 4], [2, 5], [3, 6]], [[7, 10], [8, 11], [9, 12]]]).astype(np.float32)
    np.testing.assert_array_equal(input_b.asnumpy(), expect_output)

    # 3.Contiguous to Discontinuous
    input_a = Tensor(np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]), ms.float32)
    dis_ctg_a = ops.transpose(input_a, input_perm)
    input_b = Tensor(np.array([[[13, 14], [15, 16], [17, 18]], [[19, 20], [21, 22], [23, 24]]]), ms.float32)
    copy_with_slice(dis_ctg_a, input_b)
    expect_output = np.array([[[13, 14], [15, 16], [17, 18]], [[19, 20], [21, 22], [23, 24]]]).astype(np.float32)
    np.testing.assert_array_equal(dis_ctg_a.asnumpy(), expect_output)

    # 4.Discontinuous to Discontinuous
    input_a = Tensor(np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]), ms.float32)
    input_b = Tensor(np.array([[[13, 14, 15], [16, 17, 18]], [[19, 20, 21], [22, 23, 24]]]), ms.float32)
    dis_ctg_a = ops.transpose(input_a, input_perm)
    dis_ctg_b = ops.transpose(input_b, input_perm)
    copy_with_slice(dis_ctg_a, dis_ctg_b)
    expect_output = np.array([[[13, 16], [14, 17], [15, 18]], [[19, 22], [20, 23], [21, 24]]]).astype(np.float32)
    np.testing.assert_array_equal(dis_ctg_a.asnumpy(), expect_output)

