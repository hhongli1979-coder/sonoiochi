# Copyright 2020 Huawei Technologies Co., Ltd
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
from mindspore.common import dtype as mstype
from mindspore import nn
from mindspore import Tensor
from mindspore.ops import composite as C
from mindspore import context

context.set_context(mode=context.GRAPH_MODE, save_graphs=True, save_graphs_path='./ir_s1')


class ForwardNet(nn.Cell):
    def construct(self, x, y):
        def f(x,y):
            return x + y
        def k(x,y):
            return x-x
        def g( x,y):
          if x < y :
               return f
          else:
               return k
        a = g(x,y)
        b = a(x,y)
        z = b +1
        return z
def test_forward():
    c1 = Tensor([3], mstype.int32)
    c2 = Tensor([2], mstype.int32)
    expect = Tensor([4], mstype.int32)
    forward_net = ForwardNet()
    output = forward_net(c1, c2)
    print(output)


test_forward()
