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

import mindspore.context as context
import mindspore.ops as ops
import mindspore.nn as nn

context.set_context(mode=context.GRAPH_MODE, device_target="CPU")


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.ops = ops.Log1p()

    def construct(self, x):
        return self.ops(x)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_log1p_dynamic_shape():
    """
    Feature: test dynamic shape of log1p.
    Description: test the dynamic shape output of log1p.
    Expectation: correct output shape.
    """

    from tests.st.ops.cpu.test_arithmetic_self_op import arithmetic_self_cpu_dynamic_shape_test
    net = Net()
    arithmetic_self_cpu_dynamic_shape_test(net)
