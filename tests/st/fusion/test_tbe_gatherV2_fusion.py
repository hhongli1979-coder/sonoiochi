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
import numpy as np
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.common import dtype as mstype

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
context.set_context(save_graphs=True)


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.gatherV2 = P.GatherV2()

    def construct(self, x, indices):
        x = self.gatherV2(x, indices, 0)
        return x


def test_net():
    input_x = np.random.randn(3, 39, 1).astype(np.float32)
    indices = Tensor(np.array([1, 2]), mstype.int32)
    net = Net()
    output = net(Tensor(input_x, mstype.float32), indices)
    print("result", output.asnumpy())


if __name__ == "__main__":
    test_net()
