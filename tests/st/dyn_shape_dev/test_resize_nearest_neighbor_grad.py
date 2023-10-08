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
import test_utils

from mindspore import ops
import mindspore as ms


@test_utils.run_with_cell
def resize_nearest_neighbor_grad_forward_func(x, size, align_corners):
    return ops.auto_generate.resize_nearest_neighbor_grad(x, size, align_corners)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE])
@pytest.mark.parametrize("data_type", [np.float32])
def test_resize_nearest_neighbor_grad_op_forward(context_mode, data_type):
    """
    Feature: Ops.
    Description: test op resize_nearest_neighbor_grad forward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = ms.Tensor(np.array([[[[-0.1, 0.3, 3.6], [0.4, 0.5, -3.2]]]]).astype(data_type))
    size = (2, 2)
    align_corners = False
    out = resize_nearest_neighbor_grad_forward_func(x, size, align_corners)
    expect_out = np.array([[[[0.2, 3.6], [0.9, -3.2]]]]).astype(data_type)
    np.testing.assert_allclose(out.asnumpy(), expect_out, rtol=1e-4)
    print("out:", out)
