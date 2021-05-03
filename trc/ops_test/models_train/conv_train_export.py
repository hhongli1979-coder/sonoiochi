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
from ops_utils import WrapAndExport, SingleLayer

BATCH, CHANNELS, HEIGHT, WIDTH = 2, 8, 32, 32

def export(epoch_num=1):
    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU", save_graphs=False)
    # n = SingleLayer(nn.Conv2d(CHANNELS, CHANNELS, 1, has_bias=False, weight_init='normal'), CHANNELS)
    # n = SingleLayer(nn.Conv2d(CHANNELS, CHANNELS, 3, group=CHANNELS, has_bias=False, weight_init='normal'), CHANNELS)
    # n = SingleLayer(nn.Conv2d(CHANNELS, CHANNELS, (3,5), has_bias=False, weight_init='normal'), CHANNELS)
    # n = SingleLayer(nn.Conv2d(CHANNELS, CHANNELS, (3,5), group=CHANNELS, has_bias=False, weight_init='normal'), CHANNELS)
    n = SingleLayer(nn.Conv2d(CHANNELS, CHANNELS, 3, has_bias=False, weight_init='normal'), CHANNELS)
    x = Tensor(np.random.normal(10., 1., (BATCH,CHANNELS,HEIGHT,WIDTH)), mstype.float32)
    #optimizer = nn.Momentum(n.trainable_params(), 1e-1, 0.9) 
    optimizer = nn.Adam(n.trainable_params(), learning_rate=1e-2, beta1=0.9, beta2=0.999, eps=1e-4, use_locking=False, 
                         use_nesterov=False, weight_decay=0.0, loss_scale=1.0)
    WrapAndExport(n, None, optimizer, x, "conv", epoch_num, echo_grad=True)

if __name__ == "__main__":
    export()
