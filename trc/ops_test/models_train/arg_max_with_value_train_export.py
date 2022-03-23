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
"""arg_max_with_value_train_export"""

import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from ops_utils import WrapAndExport, SingleLayer

BATCH, CHANNELS, HEIGHT, WIDTH = 2, 3, 32, 32

class ArgmaxWithValueLayer(nn.Cell):
    def __init__(self):
        super().__init__()
        bias_init = Tensor(np.random.randn(CHANNELS), mstype.float32)
        self.bias = Parameter(initializer(bias_init, CHANNELS), name="bias")
        self.bias_add = P.BiasAdd()
        self.layer = P.ArgMaxWithValue()
        self.flatten = P.Flatten()

    def construct(self, x):
        x = self.bias_add(x, self.bias)
        i, v = self.layer(x)
        y = v * x
        x = self.flatten(y)
        return x

def export(epoch_num=1):
  context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
  n = ArgmaxWithValueLayer()

  x = Tensor(np.random.randn(BATCH, CHANNELS, HEIGHT, WIDTH), mstype.float32)
  optimizer = nn.Momentum(n.trainable_params(), 0.01, 0.9, use_nesterov=False)
  WrapAndExport(n, None, optimizer, x, "arg_max_with_value", epoch_num)

if __name__ == "__main__":
  export()
