# Copyright 2025 Huawei Technologies Co., Ltd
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

import mindspore as ms
from mindspore import nn, context
from mindspore.ops.auto_generate import AllToAllVGroupedMatmul
import mindspore.communication.management as D
from mindspore.communication.management import GlobalComm, _get_group, get_group_size


class AllToAllVGroupedMatmulNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.group = _get_group(GlobalComm.WORLD_COMM_GROUP)
        self.world_size = get_group_size(self.group)
        self.send_counts = [1, 1]
        self.recv_counts = [1, 1]
        self.trans_gmm_weight = False
        self.trans_mm_weight = False
        self.atoav_ag_gmm = AllToAllVGroupedMatmul(self.group, self.world_size, self.send_counts, self.recv_counts,
                                                   self.trans_gmm_weight, self.trans_mm_weight)

    def construct(self, gmm_x, gmm_weight, export_token_num, mm_x=None, mm_weight=None):
        return self.atoav_ag_gmm(gmm_x, gmm_weight, export_token_num, mm_x, mm_weight)


@pytest.mark.parametrize('mode', [context.GRAPH_MODE])
def test_alltoallv_gmm(mode):
    """
    Feature: test add_rmsnorm fusion in graph mode
    Description: test add_rmsnorm.
    Expectation: the result is the same with aclnn version of two ops
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", jit_config={"jit_level": "O0"})
    context.set_context(save_graphs=False, save_graphs_path="./graphs")
    D.init()
    gmm_net = AllToAllVGroupedMatmulNet()

    BSK = 16
    H = 256
    e = 4
    N1 = 10
    BS = 8
    N2 = 12

    # numpy calculate
    np_gmm_x = np.random.uniform(0.1, 2, size=[BSK, H]).astype(np.float16)
    np_gmm_w = np.random.uniform(0.1, 1, size=[e, H, N1]).astype(np.float16)
    export_token_num = np.array([1, 2, 3, 4, 5, 6, 7, 8])
    np_mm_x = np.random.uniform(0.1, 2, size=[BS, H]).astype(np.float16)
    np_mm_w = np.random.uniform(0.1, 1, size=[H, N2]).astype(np.float16)

    res = gmm_net(ms.Tensor(np_gmm_x), ms.Tensor(np_gmm_w), ms.Tensor(export_token_num), ms.Tensor(np_mm_x),
                  ms.Tensor(np_mm_w))

    print(res)
