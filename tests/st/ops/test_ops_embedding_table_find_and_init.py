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
from mindspore import ops, nn
from mindspore.communication import init

init()
table_id = 5


class InitNet(nn.Cell):
    def __init__(self):
        super(InitNet, self).__init__()
        self.ps_num_tensor = Tensor(1, ms.int32)
        self.ps_ids_tensor = Tensor([0], ms.int32)
        self.table_id_tensor = Tensor(table_id, ms.int32)
        self.es_op1 = ops.auto_generate.init_partition_map
        self.es_op2 = ops.auto_generate.init_embedding_hashmap
        self.depend = ops.Depend()

    def construct(self):
        es_op1 = self.es_op1(
            self.ps_num_tensor,
            self.ps_ids_tensor,
            _embedding_dim=1,
            _max_key_num=2,
            _ps_num=1,
        )
        z = self.depend(self.table_id_tensor, es_op1)
        es_op2 = self.es_op2(
            z,
            value_total_len=30,
            embedding_dim=1,
            bucket_size=100,
            initializer_mode="random_uniform",
            seed=1024,
            seed2=1024,
            _table_id=5,
        )
        return es_op2


def init_es_net_func():
    init_net = InitNet()
    _ = init_net()


class EmbeddingTableFindAndInit(nn.Cell):
    def __init__(self):
        super(EmbeddingTableFindAndInit, self).__init__()
        self.table_id = Tensor(table_id, ms.int32)
        self.embedding_dim = 1
        self.value_total_len = 30

    def construct(self, keys):
        return ops.auto_generate.embedding_table_find_and_init(
            self.table_id,
            keys,
            embedding_dim=self.embedding_dim,
            value_total_len=self.value_total_len,
            _embedding_dim=self.embedding_dim,
            _max_key_num=2,
        )


def embedding_table_find_and_init():
    net = EmbeddingTableFindAndInit()
    keys = Tensor([1, 2], ms.int64)
    out = net(keys)
    print(out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_embedding_table_find_and_init_forward_and_backward(mode):
    """
    Feature: Ops
    Description: test op EmbeddingTableFindAndInit.
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)
    init_es_net_func()
    embedding_table_find_and_init()
