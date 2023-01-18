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
import pytest
from mindspore.ops.operations import _sequence_ops as seq
from mindspore import context
from mindspore.nn import Cell
from tuple_help import TupleFactory
from mindspore.common import mutable
from mindspore.ops.composite import GradOperation


class Net(Cell):
    def __init__(self):
        super().__init__()
        self.func = seq.MakeRange()

    def construct(self, x, y, z):
        return self.func(x, y, z)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_seqence_make_range():

    def func(x, y, z):
        return tuple(range(x, y, z))

    net_ms = Net()
    input_x = 1
    input_y = 10
    input_z = 3

    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    fact = TupleFactory(net_ms, func, (input_x, input_y, input_z))
    fact.forward_cmp()


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu
@pytest.mark.env_onecard
def test_seq_slice_grad():
    """
    Feature: test sequence_make_range op
    Description: slice operation on tuple type
    Expectation: the behavior is matched to python style
    """

    input_x = mutable(1)
    input_y = mutable(10)
    input_z = mutable(3)
    dout = mutable((1, 1, 1), True)
    net_ms = Net()
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    grad_func = GradOperation(get_all=True, sens_param=True)(net_ms)
    print("grad out1 = ", grad_func(input_x, input_y, input_z, dout))
