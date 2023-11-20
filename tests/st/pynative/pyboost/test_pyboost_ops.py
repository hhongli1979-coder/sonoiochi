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
from mindspore.ops.auto_generate.gen_pyboost_func import layer_norm
import mindspore


@pytest.mark.level1
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_layer_norm_ascend():
    """
    Feature: test cast operator
    Description: test layer_norm run by pyboost
    Expectation: success
    """
    context.set_context(device_target="Ascend")
    input_x1 = Tensor(np.array([[[1, 2], [3, 4]]]).astype(np.float32))
    weight = Tensor(np.ones(2), mindspore.float32)
    bias = Tensor(np.zeros(2), mindspore.float32)
    output = layer_norm(input_x1, [2], weight, bias, 0.00001)
    assert np.allclose(output[0].asnumpy(), [[[-1.0, 1.0], [-1.0, 1.0]]])
    assert np.allclose(output[1].asnumpy(), [[[1.5], [3.5]]])
    assert np.allclose(output[2].asnumpy(), [[[2.0], [2.0]]])
