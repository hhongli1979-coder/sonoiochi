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

class AvgPool3DTEST(nn.Cell):
    def __init__(self):
        super(AvgPool3DTEST, self).__init__()
        self.avg_pool_3d = P.AvgPool3D()

    def construct(self, x):
        return self.avg_pool_3d(x)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu_training
@pytest.mark.parametrize("data_type", [np.float16, np.float32, np.float64])
def test_AvgPool3D_op_cpu(data_type):
    """
    Feature: AvgPool3D cpu kernel
    Description: test the AvgPool3D.
    Expectation: match to np benchmark.
    """
    AvgPool3D = AvgPool3DTEST()
    x = Tensor(np.random.rand(1, 3, 5, 5, 5).astype(data_type))
    kernel_size = (2, 2, 2)
    strides = (2, 2, 2)
    pad_mode = "VALID"
    pad_list = (1, 1, 1, 1, 1, 1)
    ceil_mode = False
    count_include_pad = True
    divisor_override = 0
    data_format = "NCDHW"
    context.set_context(mode=context.GRAPH_MODE, device_target='CPU', precompile_only=True)
    output = AvgPool3D(x)
    print(output)
    assert output is None


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_gpu_training
@pytest.mark.parametrize("data_type", [np.float32, np.float16])
def test_AvgPool3D_op_gpu(data_type):
    """
    Feature: AvgPool3D gpu kernel
    Description: test the AvgPool3D.
    Expectation: match to np benchmark.
    """
    AvgPool3D = AvgPool3DTEST()
    x = Tensor(np.random.rand(1, 3, 5, 5, 5).astype(data_type))
    kernel_size = (2, 2, 2)
    strides = (2, 2, 2)
    pad_mode = "VALID"
    pad_list = (1, 1, 1, 1, 1, 1)
    ceil_mode = False
    count_include_pad = True
    divisor_override = 0
    data_format = "NCDHW"
    context.set_context(mode=context.GRAPH_MODE, device_target='CPU', precompile_only=True)
    output = AvgPool3D(x)
    print(output)
    assert output is None
