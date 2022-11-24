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

import mindspore.common.dtype as mstype
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")


class QuantDTypeCastNet(nn.Cell):
    def __init__(self, src_t=mstype.int8, dst_t=mstype.float32, axis=0):
        super(QuantDTypeCastNet, self).__init__()
        self.dequant = P.QuantDTypeCast(src_t, dst_t, axis)

    def construct(self, x, scales, zps, mean_corrs, var_corrs):
        return self.dequant(x, scales, zps, mean_corrs, var_corrs)


@pytest.mark.level1
@pytest.mark.env_onecard
def test_quant_int64():
    quant_net = QuantDTypeCastNet(mstype.int8, mstype.float32, 0)
    x = Tensor(np.array([1], np.int8), dtype=mstype.int8)
    scales = Tensor(np.array([0.1], np.float32), dtype=mstype.float32)
    zps = Tensor(np.array([12], np.float32), dtype=mstype.int32)
    mean_corrs = Tensor(np.array([0.5], np.float32), dtype=mstype.float32)
    var_corrs = Tensor(np.array([2], np.float32), dtype=mstype.float32)
    ms_out = quant_net(x, scales, zps, mean_corrs, var_corrs)
    print(ms_out)
