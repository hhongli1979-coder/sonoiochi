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
from mindspore.ops import auto_generate as P
from mindspore.ops.composite import GradOperation

class ConvertToDynamicNet(nn.Cell):
    def __init__(self, is_dynamic_rank):
        super(ConvertToDynamicNet, self).__init__()
        self.convert_to_dynamic = P.ConvertToDynamic(is_dynamic_rank)

    def construct(self, x):
        return self.convert_to_dynamic(x)


class ConvertToDynamicGradNet(nn.Cell):
    def __init__(self, network):
        super(ConvertToDynamicGradNet, self).__init__()
        self.grad = GradOperation(get_all=True)
        self.network = network

    def construct(self, input_):
        return self.grad(self.network)(input_)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu_training
@pytest.mark.parametrize("data_type", [np.float32, np.float16])
def test_convert_to_dynamic_op_cpu(data_type):
    """
    Feature: ConvertToDynamic cpu kernel
    Description: test the convert_to_dynamic with is_dynamic_rank = 1.0.
    Expectation: match to np benchmark.
    """
    convert_to_dynamic = ConvertToDynamicNet(True)
    x = Tensor(np.array([-2.0, -1.0, 1.0, 2.0]).astype(data_type))
    context.set_context(mode=context.GRAPH_MODE, device_target='CPU', precompile_only=True)
    output = convert_to_dynamic(x)
    print(output)
    assert output is None

    grad = ConvertToDynamicGradNet(ConvertToDynamicNet(True))
    grad_output = grad(x)
    print(grad_output)
    assert grad_output is None
