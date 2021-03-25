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

import numpy as np
import pytest

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor, Parameter
import mindspore.ops as ops
import mindspore.common.dtype as mstype

context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

var_np = np.random.rand(3, 3).astype(np.float32)
accum_np = np.random.rand(3, 3).astype(np.float32)
accum_update_np = np.random.rand(3, 3).astype(np.float32)


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.apply_adadelta = ops.ApplyAdadelta()
        self.var = Parameter(Tensor(var_np), name="var")
        self.accum = Parameter(Tensor(accum_np), name="accum")
        self.accum_update = Parameter(Tensor(accum_update_np), name="accum_update")

    def construct(self, lr, rho, epsilon, grad):
        return self.apply_adadelta(self.var, self.accum, self.accum_update, lr, rho, epsilon, grad)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_apply_adadelta():
    # numpy op
    grident_np = np.random.rand(3, 3).astype(np.float32)
    lr_np = 0.1
    rho_np = 0.9
    epsilon_np = 1e-6

    expect_accum_np = rho_np * accum_np + (1 - rho_np) * grident_np * grident_np
    update = (
        np.sqrt(accum_update_np + epsilon_np) * grident_np / np.sqrt(expect_accum_np + epsilon_np)
    )
    expect_accum_update_np = rho_np * accum_update_np + (1 - rho_np) * update * update
    expect_var_np = var_np - lr_np * update

    net = Net()
    lr = Tensor(lr_np, mstype.float32)
    rho = Tensor(rho_np, mstype.float32)
    epsilon = Tensor(epsilon_np, mstype.float32)
    grad = Tensor(grident_np)
    out = net(lr, rho, epsilon, grad)
    res_var_mindspore = out[0].asnumpy()
    res_accum_mindspore = out[1].asnumpy()
    res_accum_update_mindspore = out[2].asnumpy()
    eps = np.array([1e-6 for i in range(9)]).reshape(3, 3)

    assert np.all(expect_var_np - res_var_mindspore < eps)
    assert np.all(expect_accum_np - res_accum_mindspore < eps)
    assert np.all(expect_accum_update_np - res_accum_update_mindspore < eps)
