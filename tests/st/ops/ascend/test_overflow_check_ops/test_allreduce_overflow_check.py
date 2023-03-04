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
import mindspore as ms
from mindspore import Tensor, nn, ops
from mindspore import dtype as mstype
from mindspore.communication.management import init
from mindspore.ops._primitive_cache import _get_cache_prim
from mindspore.ops.operations.math_ops import NPUGetFloatStatusV2, NPUClearFloatStatusV2

ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend")
init()


class AllReduceOverflowCheckNet(nn.Cell):

    def __init__(self):
        super(AllReduceOverflowCheckNet, self).__init__()
        self.add = ops.Add()
        self.base0 = Tensor(0, mstype.int32)
        self.reduce_all = ops.ReduceAll(keep_dims=False)
        self.equal = ops.Equal()
        self.all_reduce = ops.AllReduce()

    def start_overflow_check(self, pre_cond, compute_input):
        status = Tensor([0] * 8, mstype.int32)
        status = ops.depend(status, pre_cond)
        # clear overflow buffer
        clear_status = _get_cache_prim(NPUClearFloatStatusV2)()(status)
        compute_input = ops.depend(compute_input, clear_status)
        return status, compute_input

    def get_overflow_status(self, status, compute_output):
        status = ops.depend(status, compute_output)
        get_status = _get_cache_prim(NPUGetFloatStatusV2)()(status)
        # sum overflow flag over devices
        flag_reduce = self.all_reduce(get_status)
        # get_status not equal to [0]*8 means overflow
        flag = self.equal(self.base0, flag_reduce)
        status = ops.depend(status, flag)
        clear_status = _get_cache_prim(NPUClearFloatStatusV2)()(status)
        flag = ops.depend(flag, clear_status)
        overall_finite = self.reduce_all(flag)
        return not overall_finite

    def construct(self, x1, x2):
        y1 = self.add(x1, x1)
        status, compute_input = self.start_overflow_check(y1, x2)
        y3 = self.all_reduce(compute_input)
        cond = self.get_overflow_status(status, y3)
        return cond


def test_allreduce_overflow_check():
    """
    Feature: HCCL overflow check
    Description: Check HCCL overflow capacity when overflow
    Expectation: success
    """
    net = AllReduceOverflowCheckNet()
    overflow_status = net(Tensor(1, mstype.float32), Tensor(np.nan, mstype.float32))
    assert overflow_status
