# Copyright 2025 Huawei Technologies Co., Ltd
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
from tests.mark_utils import arg_mark
import mindspore as ms
from mindspore import nn, Tensor, ops
from .util import Capture, capture


class ReuseFp32Bf16Net(nn.Cell):
    def construct(self, x):
        x.add_(10)
        return x


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_fp32_bf16_reuse():
    """
    Feature: test fp32 bf16 reuse
    Description: test fp32 bf16 reuse
    Expectation: No exception.
    """
    ms.set_context(mode=ms.GRAPH_MODE, device_target='Ascend')

    cap = Capture('print_insert_placeholder_for_tensor_name', 'Print')
    with capture(cap):
        net = ReuseFp32Bf16Net()
        x = Tensor(np.ones([2, 2]).astype(np.float32))
        expect = np.ones([2, 2]).astype(np.float32) + 10
        output = net(x)
        assert np.allclose(output.asnumpy(), expect, 1.0e-5, 1.0e-5)

    patterns = ['Default/prt_net-PrtNet/Print-op',
                'Default/prt_net-PrtNet/Depend-op']
    cap.check_output(patterns)
