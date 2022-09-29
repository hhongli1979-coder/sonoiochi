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
from mindspore import dtype as msdtype
from mindspore.common.api import ms_function
from mindspore.ops.composite import GradOperation
from mindspore.ops.operations import _grad_ops as G

context.set_context(mode=context.GRAPH_MODE, device_target='CPU')


class Grad(nn.Cell):
    def __init__(self, network):
        super(Grad, self).__init__()
        self.grad = GradOperation(get_all=True, sens_param=True)
        self.network = network

    @ms_function
    def construct(self, input_, output_grad):
        return self.grad(self.network)(input_, output_grad)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_net():
    x = np.arange(1 * 1 * 6 * 6).reshape((1, 1, 6, 6)).astype(np.float32)
    net = nn.AvgPool2d(kernel_size=3, stride=2, pad_mode='valid')
    out = net(Tensor(x))

    out_shape = out.asnumpy().shape
    sens = np.arange(int(np.prod(out_shape))).reshape(out_shape).astype(np.float32)
    backword_net = Grad(net)
    output = backword_net(Tensor(x), Tensor(sens))
    print(len(output))
    print(output[0].asnumpy())


class AvgPoolGrad(nn.Cell):
    def __init__(self):
        super(AvgPoolGrad, self).__init__()
        self.grad = G.AvgPoolGrad(kernel_size=2, strides=2, pad_mode="VALID")

    def construct(self, x, y, dy):
        return self.grad(x, y, dy)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_avgpool_grad_cpu_dynamic_shape():
    """
    Feature: test dynamic shape of avg_pool_grad.
    Description: test the dynamic shape output of avg_pool_grad.
    Expectation: correct output shape.
    """

    x_dyn = Tensor(shape=[None, 32, None, None], dtype=msdtype.float32)
    y_dyn = Tensor(shape=[None, 32, None, None], dtype=msdtype.float32)
    dy_dyn = Tensor(shape=[None, 32, None, None], dtype=msdtype.float32)
    net = AvgPoolGrad()
    net.set_inputs(x_dyn, y_dyn, dy_dyn)
    x = np.random.randn(2, 32, 9, 9)
    y = np.random.randn(2, 32, 4, 4)
    dy = np.random.randn(2, 32, 4, 4)
    output = net(Tensor(x, msdtype.float32), Tensor(y, msdtype.float32), Tensor(dy, msdtype.float32))
    expect_out_shape = (2, 32, 9, 9)
    assert output.asnumpy().shape == expect_out_shape
