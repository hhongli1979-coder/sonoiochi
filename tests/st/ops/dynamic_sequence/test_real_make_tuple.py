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


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_real_make_tuple():
    class Net(Cell):
        def __init__(self):
            super().__init__()
            self.func = seq.SequenceMul()

        def construct(self, *x):
            make_tuple = (x[0], x[1], x[2])
            return self.func(make_tuple, x[3])

    def func(*x):
        make_tuple = (x[0], x[1], x[2])
        return make_tuple * x[3]

    net_ms = Net()
    input_x = 1
    input_y = 2
    input_z = 3
    scalar = 2
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    fact = TupleFactory(net_ms, func, (input_x, input_y, input_z, scalar))
    fact.forward_cmp()
    fact.grad_impl()
