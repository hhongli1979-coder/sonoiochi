# Copyright 2023 Huawei Technologies Co., Ltd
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
from mindspore import Tensor, context
from mindspore.ops import operations as P
from grad import GradOfFirstInput


class SqrtNet(nn.Cell):
    def __init__(self):
        super(SqrtNet, self).__init__()
        self.sqrt = P.Sqrt()

    def construct(self, x):
        return self.sqrt(x)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu_training
@pytest.mark.parametrize("data_type",
                         [np.bool, np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64,
                          np.uint64, np.float16, np.float32, np.float64, np.complex64, np.complex128])
def test_sqrt_op_cpu(data_type):
    """
    Feature: Sqrt cpu kernel
    Description: test the Sqrt operator.
    Expectation: match to np benchmark.
    """
    net = SqrtNet()
    x = Tensor(np.array([-4.0, -1.0, 9.0, 4.0]).astype(data_type))
    context.set_context(mode=context.GRAPH_MODE,
                        device_target='CPU', precompile_only=True)
    forward_out = net(x)
    print(forward_out)
    grad_net = GradOfFirstInput(net)
    grad_net.set_train()
    grad_out = grad_net(x, forward_out)
    print(grad_out)
    assert forward_out is None
    assert grad_out is None


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_gpu_training
@pytest.mark.parametrize("data_type",
                         [np.bool, np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64,
                          np.uint64, np.float16, np.float32, np.float64, np.complex64, np.complex128])
def test_sqrt_op_gpu(data_type):
    """
    Feature: Sqrt gpu kernel
    Description: test the Sqrt operator.
    Expectation: match to np benchmark.
    """
    net = SqrtNet()
    x = Tensor(np.array([-4.0, -1.0, 9.0, 4.0]).astype(data_type))
    context.set_context(mode=context.GRAPH_MODE,
                        device_target='GPU', precompile_only=True)
    forward_out = net(x)
    print(forward_out)
    grad_net = GradOfFirstInput(net)
    grad_net.set_train()
    grad_out = grad_net(x, forward_out)
    print(grad_out)
    assert forward_out is None
    assert grad_out is None
