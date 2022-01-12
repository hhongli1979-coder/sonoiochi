# Copyright 2019 Huawei Technologies Co., Ltd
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
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.common.api import ms_function
from mindspore.ops import operations as P

context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

class Net(nn.Cell):
    def __init__(self, indices, values, shape, start, size):
        super(Net, self).__init__()
        self.sparse_slice = P.SparseSlice()
        self.indices = indices
        self.values = values
        self.shape = shape
        self.start = start
        self.size = size
    
    def construct(self):
        return self.sparse_slice(self.indices, self.values, self.shape, self.start, self.size)

input_indices = Tensor(np.array([[0, 1], [1, 2], [1, 3], [2, 2]]).astype(np.int64))
input_values = Tensor(np.array([1, 2, 3, 4]).astype(np.int64))
input_shape = Tensor(np.array([3, 4]).astype(np.int64))
input_start = Tensor(np.array([0, 1]).astype(np.int64))
input_size = Tensor(np.array([2, 3]).astype(np.int64))

def test_net():
    net = Net(input_indices, input_values, input_shape, input_start, input_size)
    output = net()
    output_indices = output.indices
    output_values = output.values
    output_shape = output.dense_shape
    print(output_indices.asnumpy())
    print(output_values.asnumpy())
    print(output_shape.asnumpy())

    assert np.all([[0, 1], [1, 2], [1, 3]] == output_indices.asnumpy())
    assert np.all([1, 2, 3] == output_values.asnumpy())
    assert np.all([2, 3] == output_shape.asnumpy())


