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
import mindspore as ms
from mindspore import jit
from mindspore import ops
from mindspore import nn
from mindspore import context


def test_lazy_op1():
    """
    Feature: Set Constants Scalar as mutable.
    Description: Check whether scalar is broaden.
    Expectation: while won't stuck in infer process.
    """
    class Net(nn.Cell):
        def __init__(self):
            super().__init__()

        @jit
        def construct(self, x):
            x = ops.add(x, x)
            out = ops.matmul(x, x)
            out = ops.add(out, out)
            return out

    context.set_context(save_graphs=True, save_graphs_path="./graph_ir")
    context.set_context(mode=context.GRAPH_MODE)
    input_x = ms.Tensor([1], ms.int32)
    input_x_dyn = ms.Tensor(shape=[None], dtype=ms.int32)
    net = Net()
    net.set_inputs(input_x_dyn)
    out = ops.grad(net)(input_x)
    print("grad:", out)


def test_lazy_op2():
    """
    Feature: Set Constants Scalar as mutable.
    Description: Check whether scalar is broaden.
    Expectation: while won't stuck in infer process.
    """
    class Net(nn.Cell):
        def __init__(self):
            super().__init__()

        @jit
        def construct(self, x, y):
            x = ops.add(x, x)
            y = ops.add(y, y)
            out = ops.BroadcastTo(y.shape)(x)
            out = ops.add(out, out)
            return out

    context.set_context(save_graphs=True, save_graphs_path="./graph_ir")
    context.set_context(mode=context.GRAPH_MODE)
    input_x = ms.Tensor([1, 2, 3], ms.int32)
    input_y = ms.Tensor([[4, 5, 6], [7, 8, 9]], ms.int32)
    input_x_dyn = ms.Tensor(shape=[None], dtype=ms.int32)
    input_y_dyn = ms.Tensor(shape=[None, None], dtype=ms.int32)
    net = Net()
    net.set_inputs(input_x_dyn, input_y_dyn)
    # out = ops.grad(net)(input_x, input_y)
    out = net(input_x, input_y)
    print("out:", out)