# Copyright 2019 Huawei Technologies Co., Ltd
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
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.nn as nn
import numpy as np
import mindspore.context as context
from mindspore.common.initializer import initializer
from mindspore.common.parameter import Parameter

context.set_context(mode=context.GRAPH_MODE, device_target='CPU')


class NetSoftmaxWithCrossEntropy(nn.Cell):
    def __init__(self):
        super(NetSoftmaxWithCrossEntropy, self).__init__()
        self.SoftmaxWithCrossEntropy = P.SoftmaxCrossEntropyWithLogits()

    def construct(self, logits, labels):
        return self.SoftmaxWithCrossEntropy(logits, labels)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_net():
    SoftmaxWithCrossEntropy = NetSoftmaxWithCrossEntropy()
    logits = Tensor(np.array([[1, 1, 10],
                              [1, 10, 1],
                              [10, 1, 1]]).astype(np.float32))
    labels = Tensor(np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]]).astype(np.float32))
    expect0 = np.array([0.00024673, 0.00024673, 0.00024673]).astype(np.float32)
    expect1 = np.array([[4.1126452e-05, 4.1126452e-05, -8.2234539e-05],
                        [4.1126452e-05, -8.2234539e-05, 4.1126452e-05],
                        [-8.2234539e-05, 4.1126452e-05, 4.1126452e-05]]).astype(np.float32)
    output = SoftmaxWithCrossEntropy(logits, labels)

    print(output[0])
    print(output[1])
    error = 1.0e-6
    diff0 = output[0].asnumpy() - expect0
    print(diff0)
    assert np.all(abs(diff0) < error)
    print(diff1)
    diff1 = output[1].asnumpy() - expect1
    assert np.all(abs(diff1) < error)


test_net()
