#  Copyright (c) Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.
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
from tests.st.dyn_shape_dev import test_utils

import mindspore as ms
from mindspore import Tensor, context
from mindspore import ops


def init_partition_map_func(
    ps_num,
    ps_ids,
    partition_num=65537
):
    return ops.auto_generate.init_partition_map(
        ps_num,
        ps_ids,
        partition_num
    )


@test_utils.run_with_cell
def init_partition_map_forward_func(ps_num, ps_ids):
    return init_partition_map_func(ps_num, ps_ids)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_init_partition_map_forward(mode):
    """
    Feature: Ops
    Description: test op EmbeddingTableExport.
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)
    ps_num = Tensor(2, ms.int32)
    ps_ids = Tensor([1, 2], ms.int32)
    _ = init_partition_map_forward_func(ps_num, ps_ids)
