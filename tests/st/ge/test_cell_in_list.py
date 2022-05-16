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
import config_env
import mindspore.context as context
from mindspore import Tensor, nn
from mindspore.common import dtype as mstype

context.set_context(mode=context.GRAPH_MODE)


class SingleCell(nn.Cell):
    def __init__(self, i):
        super().__init__()
        self.i = i

    def construct(self, x):
        return self.i * x


class CellInList(nn.Cell):
    def __init__(self):
        super().__init__()
        self.cell_list = nn.CellList()
        self.cell_list.append(SingleCell(4))
        self.cell_list.append(SingleCell(5))
        self.cell_list.append(SingleCell(6))

    def construct(self, t, x):
        out = t
        while x < 3:
            add = self.cell_list[x](t)
            out = out + add
            x += 1
        return out


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_cell_in_list_ge():
    """
    Feature: Switch layer in while in ge backend.
    Description: test recursive switch layer in ge backend.
    Expectation: success.
    """
    net = CellInList()
    t = Tensor(20, mstype.int32)
    x = Tensor(0, mstype.int32)
    out = net(t, x)
    config_env.del_env()
    assert out == Tensor(320, mstype.int32)
