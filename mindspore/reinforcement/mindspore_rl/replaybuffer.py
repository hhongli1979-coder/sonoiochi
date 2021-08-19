# Copyright 2021 Huawei Technologies Co., Ltd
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

from mindspore.ops import operations as P
from mindspore import context
import mindspore as ms
import numpy as np
from mindspore import Tensor
from mindspore.common.api import ms_function
from mindspore.common.parameter import Parameter, ParameterTuple
import mindspore.nn as nn

def _create_tensor(capacity, shapes, types):
    buffer = []
    for i in range(len(shapes)):
        buffer.append(Parameter(Tensor(np.zeros(((capacity,) + shapes[i])),
                                       types[i]), name='buffer', requires_grad=False))
    return buffer

class ReplayBuffer(nn.Cell):
    def __init__(self, batch_size, capacity, shapes, types):
        nn.Cell.__init__(self)
        self.buffer = ParameterTuple(_create_tensor(capacity, shapes, types))
        self._capacity = capacity
        self.count = Parameter(Tensor(0, ms.int32), name="count", requires_grad=False)
        self.head = Parameter(Tensor(0, ms.int32), name="head", requires_grad=False)
        self.zero = Tensor(0, ms.int32)
        self.buffer_append = P.BufferAppend(self._capacity, shapes, types)
        self.buffer_get = P.BufferGetItem(self._capacity, shapes, types)
        self.buffer_sample = P.BufferSample(self._capacity, batch_size, shapes, types)
        if context.get_context('device_target') in ['Ascend']:
            self.buffer_append.add_prim_attr('primitive_target', 'CPU')
            self.buffer_get.add_prim_attr('primitive_target', 'CPU')
            self.buffer_sample.add_prim_attr('primitive_target', 'CPU')

        self.reshape = P.Reshape()
        self.assign = P.Assign()

        self.greater_equal = P.GreaterEqual()
        self.capacity_tensor = Tensor([capacity,], ms.int32)


    def insert(self, exp):
        return self.buffer_append(self.buffer, exp, self.count, self.head)

    def get_item(self, index):
        return self.buffer_get(self.buffer, self.count, self.head, index)

    def sample(self):
        return self.buffer_sample(self.buffer, self.count, self.head)

    def reset(self):
        success = self.assign(self.count, self.zero)
        return success

    def size(self):
        return self.count.asnumpy()

    def full(self):
        count = self.reshape(self.count, (1,))
        capacity = self.reshape(self.capacity_tensor, (1,))
        return self.greater_equal(count, capacity)
        
