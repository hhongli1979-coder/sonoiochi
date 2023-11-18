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
from mindspore import Tensor, context
from mindspore.ops.auto_generate.gen_pyboost_func import neg, sin
from mindspore.ops.auto_generate.gen_pyboost_func import greater_equal, greater


@pytest.mark.level1
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_neg_ascend():
    """
    Feature: test cast operator
    Description: test neg run by pyboost
    Expectation: success
    """
    context.set_context(device_target="Ascend")
    x = Tensor(np.array([-5.0, 1.5, 3.0, 100.0]).astype(np.float32))
    neg_output = neg(x)
    expect_output = [5.0, -1.5, -3.0, -100.0]
    assert np.allclose(neg_output.asnumpy(), expect_output)
    assert np.allclose(x.__neg__().asnumpy(), expect_output)
    assert np.allclose(x.neg().asnumpy(), expect_output)


def test_sin_ascend():
    """
    Feature: test cast operator
    Description: test sin run by pyboost
    Expectation: success
    """
    context.set_context(device_target="Ascend")
    data = np.array([-0.5, 1.5, 3.0, 100]).astype(np.float32)
    x = Tensor(data)
    output = sin(x)
    expect_output = np.sin(data)
    assert np.allclose(output.asnumpy(), expect_output)




@pytest.mark.level1
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_greater_equal_ascend():
    """
    Feature: test cast operator
    Description: test range run by pyboost
    Expectation: success
    """
    x = Tensor(np.array([[1, 2], [3, 4]]).astype(np.float32))
    y = Tensor(np.array([[1, 1], [4, 4]]).astype(np.float32))
    output = greater_equal(x, y)
    assert np.allclose(output.asnumpy(), [[True, True], [False, True]])



@pytest.mark.level1
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_greater_ascend():
    """
    Feature: test cast operator
    Description: test range run by pyboost
    Expectation: success
    """
    context.set_context(device_target="Ascend")
    x = Tensor(np.array([[1, 2], [3, 4]]).astype(np.float32))
    y = Tensor(np.array([[1, 1], [4, 4]]).astype(np.float32))
    output = greater(x, y)
    assert np.allclose(output.asnumpy(), [[False, True], [False, False]])
