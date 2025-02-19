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

import os
import numpy as np
import pytest

import mindspore as ms
from mindspore import dtype as mstype
from mindspore import nn, Tensor, context, Parameter, ops
from mindspore.ops.auto_generate import AllToAllVAllGatherGroupedMatmul
import mindspore.communication.management as D
from mindspore.communication.management import GlobalComm, get_rank, _get_group, get_group_size


def get_empty_tensor(dtype=mstype.float32):
    x = Tensor([1], dtype)
    output = ops.slice(x, (0,), (0,))
    return output


class AllToAllVAllGatherGroupedMatmulNet(nn.Cell):
    def __init__(self, split_item=3, group_type=-1):
        super().__init__()
        self.tp_flag = 1
        self.ep_group = _get_group(GlobalComm.WORLD_COMM_GROUP)
        self.tp_group = _get_group(GlobalComm.WORLD_COMM_GROUP)
        self.ep_rank_size = get_group_size(self.ep_group)
        self.tp_rank_size = get_group_size(self.tp_group)
        self.rank_id = 0
        self.atoav_ag_gmm = AllToAllVAllGatherGroupedMatmul(split_item, group_type, self.tp_flag,
                                                            self.ep_group, self.ep_rank_size, self.tp_group,
                                                            self.tp_rank_size, self.rank_id)
        self.spls = Tensor(1, ms.float32)

    def construct(self, x, weight, bias=None, scale=None, offset=None, antiquant_scale=None, antiquant_offset=None,
                  group_list=None):
        return self.atoav_ag_gmm(x, weight, bias, scale, offset, antiquant_scale, antiquant_offset, group_list,
                                 self.spls)


@pytest.mark.parametrize('mode', [context.GRAPH_MODE])
def test_alltoallv_allgather_gmm(mode):
    """
    Feature: test add_rmsnorm fusion in graph mode
    Description: test add_rmsnorm.
    Expectation: the result is the same with aclnn version of two ops
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    context.set_context(save_graphs=True, save_graphs_path="./graphs")
    D.init()
    gmm_net = AllToAllVAllGatherGroupedMatmulNet(split_item=0, group_type=-1)

    # (16, 256) * (256, 128)   (127, 88) * (88, 64)
    M0 = 16
    K0 = 256
    N0 = 128

    M1 = 127
    K1 = 88
    N1 = 64

    # numpy calculate
    np_x0 = np.random.uniform(0.1, 2, size=[M0, K0]).astype(np.float16)
    np_w0 = np.random.uniform(0.1, 1, size=[K0, N0]).astype(np.float16)

    np_x1 = np.random.uniform(0.1, 2, size=[M1, K1]).astype(np.float16)
    np_w1 = np.random.uniform(0.1, 1, size=[K1, N1]).astype(np.float16)

    except0 = np.matmul(np_x0, np_w0)
    except1 = np.matmul(np_x1, np_w1)

    # ms calculate
    x = [ms.Tensor(np_x0), ms.Tensor(np_x1)]
    w = [ms.Tensor(np_w0), ms.Tensor(np_w1)]

    b = [get_empty_tensor(dtype=mstype.float16)]
    scale = [get_empty_tensor(dtype=mstype.uint64)]
    offset = [get_empty_tensor(dtype=mstype.float32)]
    antiquant_scale = [get_empty_tensor(dtype=mstype.float16)]
    antiquant_offset = [get_empty_tensor(dtype=mstype.float16)]

    res = gmm_net(x, w, b, scale, offset, antiquant_scale, antiquant_offset)

    # compare
    np.testing.assert_allclose(except0, res[0].asnumpy(), rtol=1e-3)
    np.testing.assert_allclose(except1, res[1].asnumpy(), rtol=1e-3)
