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
"""conv_train_export"""

import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from ops_utils import WrapAndExport, SingleLayer, wrapFp16Layer

BATCH, CHANNELS, HEIGHT, WIDTH = 2, 256, 64, 64

class ConvRelu(nn.Cell):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(CHANNELS, CHANNELS, 3, group=CHANNELS, has_bias=False, weight_init='normal')
        self.relu = P.ReLU()

    def construct(self, x):
        x = self.conv(x)
        x = self.relu(x)
        return x

def export(epoch_num=1):
    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU", save_graphs=False)
    # n = SingleLayer(nn.Conv2d(CHANNELS, CHANNELS, 1, has_bias=False, weight_init='normal'), CHANNELS)
    n = SingleLayer(nn.Conv2d(CHANNELS, CHANNELS, 3, group=CHANNELS, has_bias=False, weight_init='normal'), CHANNELS)
    # n = SingleLayer(nn.Conv2d(CHANNELS, CHANNELS, (3,5), has_bias=False, weight_init='normal'), CHANNELS)
    # n = SingleLayer(nn.Conv2d(CHANNELS, CHANNELS, (3,5), group=CHANNELS, has_bias=False, weight_init='normal'), CHANNELS)
    # n = SingleLayer(nn.Conv2d(CHANNELS, CHANNELS, 3, has_bias=False, weight_init='normal'), CHANNELS)
    # n = SingleLayer(ConvRelu(), CHANNELS)


    x = Tensor(np.random.normal(0., 0.5, (BATCH,CHANNELS,HEIGHT,WIDTH)), mstype.float32)
    optimizer = nn.Momentum(n.trainable_params(), 1e-1, 0.9) 
    WrapAndExport(n, None, optimizer, x, "conv", epoch_num, echo_grad=True)

if __name__ == "__main__":
    export()
