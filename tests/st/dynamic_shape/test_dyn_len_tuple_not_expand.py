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
from mindspore import Tensor, ops
from mindspore import context

context.set_context(save_graphs=True, save_graphs_path="./graph_ir")

w = Tensor(np.random.randn(64, 3, 7, 7).astype(np.float32))
x = Tensor(np.random.randn(32, 3, 224, 224).astype(np.float32))
y = Tensor(np.random.randn(32, 3, 224, 224).astype(np.float32))

p = Tensor(3, ms.float32)

out_channel = 64
kernel_size = 7
conv = ops.Conv2D(out_channel,
                  kernel_size,
                  mode=1,
                  pad_mode="valid",
                  pad=0,
                  stride=1,
                  dilation=1,
                  group=1)
pow_ops = ops.Pow()


def test_switch_partial_dyn_len_tuple_arg():
    def called_graph_with_tuple(tuple_x, tuple_y):
        return conv(ops.tuple_getitem(tuple_x, 0), ops.tuple_getitem(tuple_y, 0)) + conv(ops.tuple_getitem(tuple_x, 1),
                                                                                         ops.tuple_getitem(tuple_y, 1))

    @ms.jit
    def test_net(arg_x, arg_y, tuple_arg):
        # Add tuple args in partial args.
        func1 = ops.partial(called_graph_with_tuple, tuple_arg)
        func2 = ops.partial(called_graph_with_tuple, tuple_arg)
        cond = arg_x < arg_y

        switch_node = ops.switch(cond, func1, func2)
        # Add tuple args in call args.
        common_arg = ops.make_tuple(pow_ops(w, p), pow_ops(w, p))
        return switch_node(common_arg)

    dyn_len_tuple_arg = ms.mutable((pow_ops(x, p), pow_ops(x, p)), True)
    test_net(Tensor([1]), Tensor([2]), dyn_len_tuple_arg)


def test_switch_layer_partial_dyn_len_tuple_arg():
    def called_graph_with_tuple(tuple_x):
        return conv(ops.tuple_getitem(tuple_x, 0), ops.tuple_getitem(tuple_x, 1))

    def called_graph_no_tuple():
        return conv(pow_ops(x, p), pow_ops(w, p))

    @ms.jit
    def test_net():
        # Add tuple args in partial
        func1 = ops.partial(called_graph_with_tuple, (pow_ops(x, p), pow_ops(w, p)))
        func2 = ops.partial(called_graph_with_tuple, (pow_ops(x, p), pow_ops(w, p)))
        # Add tensor args in partial
        func3 = called_graph_no_tuple
        index = Tensor(1, ms.int32)
        switch_node = ops.switch_layer(pow_ops(index, index), (func1, func2, func3))
        return switch_node()

    test_net()


def test_simple_call_tuple_in_tuple_dyn_len_arg():
    def called_graph_with_tuple1(tuple_x, tuple_tuple_y, tensor_z):
        result1 = conv(ops.tuple_getitem(tuple_x, 0), ops.tuple_getitem(tuple_x, 1))
        tuple_0 = ops.tuple_getitem(tuple_tuple_y, 0)
        result2 = conv(ops.tuple_getitem(tuple_0, 0), ops.tuple_getitem(tuple_0, 1))
        tensor_1 = ops.tuple_getitem(tuple_tuple_y, 1)
        result3 = conv(tensor_1, tensor_z)
        return result1 + result2 + result3

    def called_graph_with_tuple2(tuple_x, tuple_tuple_y, tensor_z):
            result1 = conv(ops.tuple_getitem(tuple_x, 0), ops.tuple_getitem(tuple_x, 1))
            tuple_0 = ops.tuple_getitem(tuple_tuple_y, 0)
            result2 = conv(ops.tuple_getitem(tuple_0, 0), ops.tuple_getitem(tuple_0, 1))
            tensor_1 = ops.tuple_getitem(tuple_tuple_y, 1)
            result3 = conv(tensor_1, tensor_z)
            return result1 + result2 + result3

    @ms.jit
    def test_net(arg1, arg2):
        # Tuple arg.
        tuple_x_arg = (pow_ops(x, p), pow_ops(w, p))
        # TupleTuple arg.
        tuple_0_arg = (pow_ops(x, p), pow_ops(w, p))
        tensor_1_arg = pow_ops(x, p)
        tuple_tuple_y_arg = (tuple_0_arg, tensor_1_arg)
        # TensorArg
        tensor_z_arg = pow_ops(w, p)
        cond = arg1 < arg2
        switch_node = ops.switch(cond, called_graph_with_tuple1, called_graph_with_tuple2)
        return switch_node(tuple_x_arg, tuple_tuple_y_arg,
                           tensor_z_arg)

    test_net(Tensor([1]), Tensor([2]))
