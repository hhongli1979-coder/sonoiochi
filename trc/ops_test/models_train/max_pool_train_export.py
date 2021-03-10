# Copyright 2021 Huawei Technologies Co., Ltd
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
"""max_pool_train_export"""

import sys
import numpy as np
from train_utils import saveInOut, TrainWrap
from mindspore import Tensor, nn, context
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.train.serialization import export
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer

BATCH = 2
CHANNELS = 3
HEIGHT = 32
WIDTH = 32

class SingleLayer(nn.Cell):
    """SingleLayer"""
    def __init__(self):
        super().__init__()
        bias_init = Tensor(np.random.randn(CHANNELS), mstype.float32)
        self.bias = Parameter(initializer(bias_init, CHANNELS), name="bias")
        self.bias_add = P.BiasAdd()
        self.layer = nn.MaxPool2d(kernel_size=3, stride=2, pad_mode='same')
        self.flatten = P.Flatten()

    def construct(self, x_in):
        out = self.bias_add(x_in, self.bias)
        out = self.layer(out)
        out = self.flatten(out)
        return out

context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
n = SingleLayer()

x = Tensor(np.random.randn(BATCH, CHANNELS, HEIGHT, WIDTH), mstype.float32)
output = n(x)
label =  Tensor(np.zeros(output.shape).astype(np.float32))
print(label.shape)

epoch_num = 1
if len(sys.argv) > 1:
    epoch_num = int(sys.argv[1])

loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=False, reduction="mean")
optimizer = nn.Momentum(n.trainable_params(), 0.01, 0.9, use_nesterov=False)
net = TrainWrap(n, loss_fn, optimizer)

export(net, x, label, file_name="max_pool_train", file_format='MINDIR')
saveInOut("../train_io/max_pool", x, label, n, net, epoch=epoch_num)
