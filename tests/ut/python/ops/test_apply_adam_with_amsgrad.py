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
""" test apply_adam_with_amsgrad """
import math
import pytest
import numpy as np

import mindspore.nn as nn
from mindspore import Tensor, Parameter, context
from mindspore.ops import operations as P
from mindspore import dtype as mstype


expect_var = np.array([[0.2, 0.2], [0.2, 0.2]]).astype(np.float32)
expect_m = np.array([[0.1, 0.2], [0.4, 0.3]]).astype(np.float32)
expect_v = np.array([[0.2, 0.1], [0.3, 0.4]]).astype(np.float32)
expect_vhat = np.array([[0.1, 0.2], [0.6, 0.2]]).astype(np.float32)
expect_grad = np.array([[0.4, 0.2], [0.2, 0.3]]).astype(np.float32)
expect_beta1 = 0.9
expect_beta2 = 0.999
expect_eps = 1e-8
expect_lr = 0.01

expect_new_lr = expect_lr * math.sqrt(1 - expect_beta2) / (1 - expect_beta1)
expect_m = expect_m * expect_beta1 + expect_grad * (1 - expect_beta1)
expect_v = expect_v * expect_beta2 + expect_grad * expect_grad * (1 - expect_beta2)
expect_vhat = np.maximum(expect_vhat, expect_v)
expect_var = expect_var - expect_new_lr * expect_m / (np.sqrt(expect_vhat) + expect_eps)


class ApplyAdamWithAmsgradNet(nn.Cell):
    def __init__(self, beta1=0.9, beta2=0.999, epsilon=1e-8, use_locking=False):
        super(ApplyAdamWithAmsgradNet, self).__init__()
        self.apply_adam_with_amsgrad = P.ApplyAdamWithAmsgrad(beta1, beta2, epsilon, use_locking)
        self.var = Parameter(Tensor(np.array([[0.2, 0.2], [0.2, 0.2]]).astype(np.float32)), name="var")
        self.m = Parameter(Tensor(np.array([[0.1, 0.2], [0.4, 0.3]]).astype(np.float32)), name="m")
        self.v = Parameter(Tensor(np.array([[0.2, 0.1], [0.3, 0.4]]).astype(np.float32)), name="v")
        self.vhat = Parameter(Tensor(np.array([[0.1, 0.2], [0.6, 0.2]]).astype(np.float32)), name="vhat")

    def construct(self, beta1_power, beta2_power, lr, grad):
        out = self.apply_adam_with_amsgrad(self.var, self.m, self.v, self.vhat,
                                           beta1_power, beta2_power, lr, grad)
        return out

rtol = 1e-6
atol = 1e-6


def test_apply_adam_with_amsgrad():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    net = ApplyAdamWithAmsgradNet()
    gradient = Tensor(np.array([[0.4, 0.2], [0.2, 0.3]]).astype(np.float32))
    output = net(Tensor(0.9, mstype.float32), Tensor(0.999, mstype.float32), Tensor(0.01, mstype.float32), gradient)
    np.testing.assert_allclose(net.var.asnumpy(), expect_var, rtol=rtol, atol=atol)
    np.testing.assert_allclose(net.m.asnumpy(), expect_m, rtol=rtol, atol=atol)
    np.testing.assert_allclose(net.v.asnumpy(), expect_v, rtol=rtol, atol=atol)
    np.testing.assert_allclose(net.vhat.asnumpy(), expect_vhat, rtol=rtol, atol=atol)

    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    net = ApplyAdamWithAmsgradNet()
    gradient = Tensor(np.array([[0.4, 0.2], [0.2, 0.3]]).astype(np.float32))
    output = net(Tensor(0.9, mstype.float32), Tensor(0.999, mstype.float32), Tensor(0.01, mstype.float32), gradient)
    np.testing.assert_allclose(net.var.asnumpy(), expect_var, rtol=rtol, atol=atol)
    np.testing.assert_allclose(net.m.asnumpy(), expect_m, rtol=rtol, atol=atol)
    np.testing.assert_allclose(net.v.asnumpy(), expect_v, rtol=rtol, atol=atol)
    np.testing.assert_allclose(net.vhat.asnumpy(), expect_vhat, rtol=rtol, atol=atol)

    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    net = ApplyAdamWithAmsgradNet()
    gradient = Tensor(np.array([[0.4, 0.2], [0.2, 0.3]]).astype(np.float32))
    output = net(Tensor(0.9, mstype.float32), Tensor(0.999, mstype.float32), Tensor(0.01, mstype.float32), gradient)
    np.testing.assert_allclose(net.var.asnumpy(), expect_var, rtol=rtol, atol=atol)
    np.testing.assert_allclose(net.m.asnumpy(), expect_m, rtol=rtol, atol=atol)
    np.testing.assert_allclose(net.v.asnumpy(), expect_v, rtol=rtol, atol=atol)
    np.testing.assert_allclose(net.vhat.asnumpy(), expect_vhat, rtol=rtol, atol=atol)

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    net = ApplyAdamWithAmsgradNet()
    gradient = Tensor(np.array([[0.4, 0.2], [0.2, 0.3]]).astype(np.float32))
    output = net(Tensor(0.9, mstype.float32), Tensor(0.999, mstype.float32), Tensor(0.01, mstype.float32), gradient)
    np.testing.assert_allclose(net.var.asnumpy(), expect_var, rtol=rtol, atol=atol)
    np.testing.assert_allclose(net.m.asnumpy(), expect_m, rtol=rtol, atol=atol)
    np.testing.assert_allclose(net.v.asnumpy(), expect_v, rtol=rtol, atol=atol)
    np.testing.assert_allclose(net.vhat.asnumpy(), expect_vhat, rtol=rtol, atol=atol)
