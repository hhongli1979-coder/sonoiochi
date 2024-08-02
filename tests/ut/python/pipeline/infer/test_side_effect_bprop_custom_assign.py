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
# ==============================================================================
import mindspore as ms
import mindspore.ops.operations as P
import mindspore.ops as ops
import mindspore.nn as nn
from mindspore import context, Tensor
from mindspore.common.parameter import Parameter
from mindspore.ops import functional as F
from mindspore.ops._grad_experimental.grad_base import bprop_getters
from mindspore.ops.primitive import PrimitiveWithInfer, prim_attr_register

context.set_context(mode=context.GRAPH_MODE)

class CustomAssign(PrimitiveWithInfer):
    @prim_attr_register
    def __init__(self):
        self.add_prim_attr('side_effect_mem', True)
        self.add_prim_attr('side_effect_backprop', True)
        self.add_prim_attr('side_effect_backprop_mem', True)

    def infer_shape(self, x_shape, y_shape):
        return x_shape

    def infer_dtype(self, x_dtype, y_dtype):
        return x_dtype

assign = P.Assign()
assign_add = P.AssignAdd()

@bprop_getters.register("CustomAssign")
def get_bprop_custom_assign_add(self):
    def bprop(x, y, out, dout):
        assign(x, x * 4)
        return F.depend((x, y), assign_add(x, dout))
    return bprop

class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.op = CustomAssign()

    def construct(self, x, y):
        assign(x, x * 2)
        return self.op(x, y)

class GradNet(nn.Cell):
    def __init__(self, net):
        super(GradNet, self).__init__()
        self.net = net
        self.grad_op = ops.GradOperation(get_all=True)

    def construct(self, x, y):
        out = self.net(x, y)
        gradient_function = self.grad_op(self.net)
        return out, gradient_function(x, y)


def test_side_effect_bprop():
    """
    Feature: Support side effect node in bprop.
    Description: Support side effect node in bprop.
    Expectation: No exception.
    """
    x = Parameter(Tensor(1, dtype=ms.int32), name='para')
    y = ms.Tensor(2, dtype=ms.int32)
    out = GradNet(Net())(x, y)
    print("out:", out)
