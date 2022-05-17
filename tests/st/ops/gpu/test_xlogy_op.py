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

import mindspore.common.dtype as mstype
import mindspore.context as context
import mindspore.nn as nn
import numpy as np
import pytest
from mindspore import Parameter, Tensor
from mindspore.ops import operations as P

context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")

x_np = np.random.rand(3, 3).astype(np.float64)
y_np = np.random.rand(3, 3).astype(np.float64)


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.xlogy = P.Xlogy()
        self.x = Parameter(Tensor(x_np), name="x")
        self.y = Parameter(Tensor(y_np), name="y")

    def construct(self):
        z = self.xlogy(self.x, self.y)
        return z


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_xlogy():
    # numpy op
    expect_output_np = x_np *np.log(y_np)
    net = Net()
    out = net()
    out_mindspore = out.asnumpy()
    print(x_np)
    print(y_np)
    print(out_mindspore)
    print(expect_output_np)
    eps = np.array([1e-6 for i in range(9)]).reshape(3, 3)
    print(np.all(abs(expect_output_np - out_mindspore) < eps))
    assert np.all(abs(expect_output_np - out_mindspore) < eps)
test_xdivy()
