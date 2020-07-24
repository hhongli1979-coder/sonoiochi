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
import mindspore
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor, Parameter
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.batchnorm = P.BatchNorm()
        self.scale = Tensor(np.ones([4]), mindspore.float32)
        self.bias = Tensor(np.ones([4]), mindspore.float32)
        self.mean = Tensor(np.ones([4]), mindspore.float32)
        self.variance = Tensor(np.ones([4]), mindspore.float32)

    def construct(self, x):
        res = self.batchnorm(x, self.scale, self.bias, self.mean, self.variance)
        return res[0]


def test_net():
    context.set_context(save_graphs=True)
    input_x = Tensor(np.ones([1, 4, 7, 1]), mindspore.float32)
    net = Net()
    output = net(input_x)
    print("##success##")
    print(output)


if __name__ == "__main__":
    test_net()
