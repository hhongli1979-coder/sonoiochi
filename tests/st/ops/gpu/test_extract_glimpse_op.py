# Copyright 2022 Huawei Technologies Co., Ltd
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
import mindspore
import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype

class Net(nn.Cell):
#class Net(Cell):
    def __init__(self, size_, centered, normalized, uniform_noise, noise):
        super(Net, self).__init__()
        self.a = size_
        #self.op = ops.ExtractGlimpse(centered = centered, normalized = normalized,
        self.op = P.ExtractGlimpse(centered = centered, normalized = normalized,
                                   uniform_noise = uniform_noise, noise = noise)

    def construct(self, x, offsets):
        return self.op(x, self.a, offsets)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_net_graph():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    #np.random,seed(0)
    #x = Tensor(np.random,randn(1, 4, 2, 3).astype(np.float32))
    x = Tensor([[[[0.0],[1.0],[2.0]],[[3.0],[4.0],[5.0]],[[6.0],[7.0],[8.0]]]], dtype=mindspore.float32)
    #size_ = Tensor(np.array([2, 2]).astype("int32"))
    size_ = Tensor((2 ,2), dtype=mindspore.int32)
    #offsets = Tensor(np.array([[0, 0]]).astype("float32"))
    offsets = Tensor([[1, 1]], dtype=mindspore.float32)
    expect = np.array([[[4.0],[5.0]],[[7.0],[8.0]]]).astype(np.float32)
    net = Net(size_, False, False, True, "uniform")
    output = net(x, offsets)
    np.testing.assert_almost_equal(output.asnumpy(), expect)

    # indices = Tensor([[0,0,1],[1,1,1],[0,1,1],[0,0,1]], dtype=mindspore.int64)
    # values = Tensor([1,2,3,2], dtype=mindspore.float64)
    # shape = Tensor([0,0,0], dtype=mindspore.int64)
    # expect = np.array([0.26894142,0.73105858,1.,1.]).astype(np.float64)
      # net = Net()
      # out = net(indices, values, shape)
    # op = ops.SparseSoftmax()
    # output = op(indices, values, shape)
    # np.testing.assert_almost_equal(output.asnumpy(), expect)

