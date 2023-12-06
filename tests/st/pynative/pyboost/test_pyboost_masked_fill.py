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
from mindspore.ops.auto_generate.gen_pyboost_func import masked_fill
import mindspore


@pytest.mark.level1
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_masked_fill_ascend():
    """
    Feature: test cast operator
    Description: test masked_fill run by pyboost
    Expectation: success
    """
    context.set_context(device_target="Ascend")
    input_x1 = Tensor(np.array([1, 2, 3, 4]).astype(np.float32))
    input_x2 = Tensor(np.array([True, True, False, True]), mindspore.bool_)
    output = masked_fill(input_x1, input_x2, 0.5)
    assert np.allclose(output.asnumpy(), [0.5, 0.5, 3, 0.5])
