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

import numpy as np
import pytest

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import composite as C

context.set_context(mode=context.GRAPH_MODE, device_target="GPU")


class DropoutNet(nn.Cell):
    def __init__(self, keep_prob):
        super(DropoutNet, self).__init__()
        self.dropout = nn.Dropout(keep_prob)

    def construct(self, x):
        return self.dropout(x)


class Grad(nn.Cell):
    def __init__(self, network):
        super(Grad, self).__init__()
        self.grad = C.GradOperation(name="get_all", get_all=True, sens_param=True)
        self.network = network

    def construct(self, input_data, sens):
        gout = self.grad(self.network)(input_data, sens)
        return gout


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_dropout():
    x = Tensor(np.ones((1024, 4096)).astype(np.float32) * 0.01)
    net = DropoutNet(0.7)
    net.set_train()
    y = net(x)
    keep_prob = np.where(y.asnumpy().reshape(-1) != 0)[0].shape[0] / (1024 * 4096)
    assert np.allclose(keep_prob, 0.7, rtol=1e-3)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_dropout_grad():
    x = Tensor(np.ones((1024, 4096)).astype(np.float32) * 0.01)
    dy = Tensor(np.ones((1024, 4096)).astype(np.float32) * 0.02)
    net = DropoutNet(0.9)
    grad = Grad(net)
    grad.set_train()
    output = grad(x, dy)
    keep_prob = np.where(output[0].asnumpy().reshape(-1) != 0)[0].shape[0] / (1024 * 4096)
    assert np.allclose(keep_prob, 0.9, rtol=1e-3)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_dropout_fp16():
    x = Tensor(np.ones((3, 2048, 4096)).astype(np.float16) * 0.01)
    net = DropoutNet(0.3)
    net.set_train()
    y = net(x)
    keep_prob = np.where(y.asnumpy().reshape(-1) != 0)[0].shape[0] / (3 * 2048 * 4096)
    assert np.allclose(keep_prob, 0.3, rtol=1e-3)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_dropout_grad_fp16():
    x = Tensor(np.ones((3, 2048, 4096)).astype(np.float16) * 0.01)
    dy = Tensor(np.ones((3, 2048, 4096)).astype(np.float16) * 0.02)
    net = DropoutNet(0.1)
    grad = Grad(net)
    grad.set_train()
    output = grad(x, dy)
    keep_prob = np.where(output[0].asnumpy().reshape(-1) != 0)[0].shape[0] / (3 * 2048 * 4096)
    assert np.allclose(keep_prob, 0.1, rtol=1e-3)
