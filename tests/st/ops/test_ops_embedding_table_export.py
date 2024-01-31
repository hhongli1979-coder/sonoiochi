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
from tests.st.dyn_shape_dev import test_utils

import mindspore as ms
from mindspore import Tensor, context
from mindspore import ops
from tests.st.ops.test_ops_embedding_init_net import init_es_net_func


def embedding_table_export_func(
    file_path,
    ps_id,
    table_id,
    embedding_dim=(2, 4),
    value_total_len=(2, 4),
    table_name=("xy1", "kj2"),
):
    op = ops.EmbeddingTableExport(embedding_dim, value_total_len, table_name=table_name)
    return op(file_path, ps_id, table_id)


@test_utils.run_with_cell
def embedding_table_export_forward_func(file_path, ps_id, table_id):
    return embedding_table_export_func(file_path, ps_id, table_id)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_embedding_table_export_forward(mode):
    """
    Feature: Ops
    Description: test op EmbeddingTableExport.
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)
    init_es_net_func()
    file_path = "./xxx.bin"
    ps_id = Tensor(1, ms.int32)
    table_id = Tensor([1, 2], ms.int32)
    _ = embedding_table_export_forward_func(file_path, ps_id, table_id)
