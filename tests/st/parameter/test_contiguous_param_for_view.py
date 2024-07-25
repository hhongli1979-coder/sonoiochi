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
# ==============================================================================
import pytest
import numpy as np

from mindspore.nn import Cell
from mindspore.common.parameter import Parameter
from mindspore import Tensor, context, ops


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_parameter_1_1(mode):
    """
    Feature: Check the names of parameters and the names of inputs of construct.
    Description: If the name of the input of construct is same as the parameters, add suffix to the name of the input.
    Expectation: No exception.
    """

    class ParamNet(Cell):
        def __init__(self, var, m, v):
            super(ParamNet, self).__init__()
            self.var = Parameter(var, name="var")
            self.m = Parameter(m, name="m")
            self.v = Parameter(v, name="v")
            self.adam = ops.Adam()

        def construct(self, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad):
            out = self.adam(self.var, self.m, self.v, beta1_power, beta2_power, lr, beta1, beta2,
                                  epsilon, grad)
            return out

    context.set_context(mode=mode)
    origin_tensor = Tensor(np.ones([3, 2, 2]).astype(np.float32))
    gradient = Tensor(np.ones([2, 2]).astype(np.float32))
    var = origin_tensor[0]
    var += 1
    m = origin_tensor[1]
    m += 1
    v = origin_tensor[2]
    v += 1
    net = ParamNet(var, m, v)
    output = net(0.9, 0.999, 0.001, 0.9, 0.999, 1e-8, gradient)
    print(output)
    print(origin_tensor)
    assert np.allclose(origin_tensor[0], var)
    assert np.allclose(origin_tensor[1], m)
    assert np.allclose(origin_tensor[2], v)
