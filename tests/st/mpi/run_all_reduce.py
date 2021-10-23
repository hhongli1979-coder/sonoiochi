# Copyright 2019-2021 Huawei Technologies Co., Ltd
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

from mindspore import Tensor
from mindspore import context
from mindspore import ms_mpi
from mindspore import nn
from mindspore.communication.management import MPI_WORLD_COMM_GROUP
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, device_target='CPU')


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.all_reduce = P.AllReduce(group=MPI_WORLD_COMM_GROUP).add_prim_attr("fusion", 1)

    def construct(self, x, y, z):
        t = (x * x, y * y, z * z)
        n_t = ()
        for i in t:
            n_t += (self.all_reduce(i),)
        return n_t


def run_all_reduce():
    """ Run all reduce"""
    size = ms_mpi.get_rank_size()
    all_reduce = Net()
    x_input = Tensor(np.zeros([3, 4]).astype(np.float32) + 2)
    y_input = Tensor(np.zeros([3, 4]).astype(np.float32) + 4)
    z_input = Tensor(np.zeros([3, 4]).astype(np.float32) + 6)
    output = all_reduce(x_input, y_input, z_input)
    assert np.equal(output[0], x_input * x_input * size).all()
    assert np.equal(output[1], y_input * y_input * size).all()
    assert np.equal(output[2], z_input * z_input * size).all()


run_all_reduce()
