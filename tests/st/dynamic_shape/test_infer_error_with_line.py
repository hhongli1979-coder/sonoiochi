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
# ============================================================================

import mindspore as ms
from mindspore import ops, nn, Tensor
from tests.mark_utils import arg_mark

class Net(nn.Cell):
    def construct(self, x):
        y = ops.reshape(x, (4, 4))
        return y

@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_infer_error_with_line():
    """
    Feature: Runtime error with line.
    Description: Test infer error with line.
    Expectation: Catch error with code line.
    """
    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level='O0')
    net = Net()
    x = Tensor([[2, 3, 5], [2, 3, 4]], ms.float32)
    dyn_input = Tensor(shape=None, dtype=ms.float32)
    try:
        net.set_inputs(dyn_input)
        net(x)
    except ValueError as e:
        assert "y = ops.reshape(x, (4, 4))" in e.args[0], "Catch error with line failed."
