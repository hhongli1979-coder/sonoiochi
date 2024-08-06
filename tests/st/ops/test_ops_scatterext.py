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
from mindspore.ops.auto_generate import scatter_ext
from mindspore import Tensor, jit, JitConfig
from tests.st.utils import test_utils

@test_utils.run_with_cell
def scatter_ext_forward_func(x, index, src, axis, reduce):
    return scatter_ext(var=x, indices=index, updates=src, axis=axis, reduce=reduce)

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
def test_scatterext_forward_mode():
    """
    Feature: Test scatter_ext with static shape in GE.
    Description: call scatter_ext with valid input.
    Expectation: return the correct value.
    """

    var_shape = [1, 5, 128, 4096]
    var = np.random.uniform(low=1, high=10, size=var_shape).astype(np.float32)
    indices_shape = [1]
    indices = np.random.randint(low=1, high=10, size=indices_shape).astype(np.int64)
    updates_shape = [1, 5, 128, 1]
    updates = np.random.uniform(low=1, high=10, size=updates_shape).astype(np.float32)

    output = (jit(scatter_ext_forward_func,
                  jit_config=JitConfig(jit_level="O2")))(Tensor(var), Tensor(indices), Tensor(updates), -1, 'update')
    expect_shape = [1, 5, 128, 4096]
    assert np.allclose(output.shape, expect_shape)
