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

import pytest
import numpy as np
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype 

class NetAngle(nn.Cell):

    def __init__(self):
        super().__init__()
        self.Angle = P.Angle()

    def construct(self, a, b):
        return self.Angle(a, b)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_angle_fp32():
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    x = np.asarray(np.complex(1 + 1j), dtype=np.complex64)
    output_ms = P.Angle()(Tensor(x))
    output_np = np.atan2(x)
    assert np.allclose(output_ms.asnumpy(), output_np)


