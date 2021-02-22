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
"""batch_mat_mul_train_export"""

import sys
import numpy as np
from mindspore import Tensor, nn, context
import mindspore.common.dtype as mstype
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from mindspore.train.serialization import export, save_checkpoint, load_checkpoint
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile, TrainWrap
from mindspore import Tensor
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import TruncatedNormal, initializer

BATCH = 2
CHANNELS = 3
HEIGHT = 32
WIDTH = 32

class SingleLayer(nn.Cell):
    def __init__(self):
        super(SingleLayer, self).__init__()
        bias_init = Tensor(np.random.randn(CHANNELS), mstype.float32)
        self.bias = Parameter(initializer(bias_init, CHANNELS), name="bias")
        self.bias_add = P.BiasAdd()
        self.layer = P.BatchMatMul()
        self.mean = P.ReduceMean(keep_dims=False)

    def construct(self, x):
        b = self.bias_add(x, self.bias)
        x = self.layer(x, b)
        x = self.mean(x, (2, 3))
        return x

context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
n = SingleLayer()

x = Tensor(np.random.normal(0., 5., (BATCH, CHANNELS, HEIGHT, WIDTH)), mstype.float32)
output = n(x)
label = Tensor(np.random.normal(0., 1., output.shape), mstype.float32)
print(label.shape)

epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

loss_fn = nn.L1Loss(reduction="mean")
optimizer = nn.SGD(n.trainable_params(), learning_rate=1e-2, momentum=0.9, dampening=0.1, weight_decay=0.0, nesterov=False, loss_scale=1.0)
net = TrainWrap(n, loss_fn, optimizer)

export(net, x, label, file_name="batch_mat_mul_train", file_format='MINDIR')
saveInOut("../train_io/batch_mat_mul", x, label, n, net, epoch=epoch_num)
