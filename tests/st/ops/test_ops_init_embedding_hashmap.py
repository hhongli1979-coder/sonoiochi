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


def init_embedding_hashmap_func(
    table_id,
    value_total_len,
    embedding_dim,
):
    return ops.auto_generate.init_embedding_hashmap(
        table_id, value_total_len, embedding_dim, _table_id=2
    )


@test_utils.run_with_cell
def init_embedding_hashmap_forward_func(table_id, value_total_len, embedding_dim):
    return init_embedding_hashmap_func(table_id, value_total_len, embedding_dim)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE])
def test_init_embedding_hashmap_forward(mode):
    """
    Feature: Ops
    Description: test op EmbeddingTableExport.
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)
    table_id = Tensor(2, ms.int32)
    value_total_len = 10
    embedding_dim = 16
    _ = init_embedding_hashmap_forward_func(table_id, value_total_len, embedding_dim)
