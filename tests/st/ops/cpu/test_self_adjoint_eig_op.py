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
import numpy as np
import pytest

import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

class NetSelfAdjointEig(nn.Cell):
    def __init__(self):
        super(NetSelfAdjointEig, self).__init__()
        self.self_adjoint_eig = P.SelfAdjointEig()

    def construct(self, x):
        return self.self_adjoint_eig(x)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('dtype', [ np.float32, np.float64,np.complex64, np.complex128 ])
def test_self_adjoint_eig(dtype):
    x = np.random.randn(3, 2, 2).astype(dtype)
    net = NetSelfAdjointEig()
    output = net(Tensor(x))
    print(output)