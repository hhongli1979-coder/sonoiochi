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
import mindspore
from mindspore import Tensor, context
from mindspore.ops.auto_generate.gen_pyboost_func import neg, erfinv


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


@pytest.mark.level1
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_erfinv_ascend():
    """
    Feature: test cast operator
    Description: test erfinv run by pyboost
    Expectation: success
    """
    context.set_context(device_target="Ascend")
    x = Tensor([0, 0.5, -0.9], mindspore.float32)
    output = erfinv(x)
    assert np.allclose(output.asnumpy(), [0, 0.47693613, -1.1630869])
