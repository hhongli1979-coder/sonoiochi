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
# ==============================================================================

import numpy as np
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.ops.composite import GradOperation


class RandomPoissonV2(nn.Cell):
    def __init__(self, network, sens_param):
        super(RandomPoissonV2, self).__init__()
        shape =
        self.randompoissonV2 = P.RandomPoissonV2()

    def construct(self, x,y,seed1,seed2):
        return self.randompoissonV2(x,y,seed1,seed2)


