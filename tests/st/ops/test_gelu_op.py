# Copyright 2024 Huawei Technologies Co., Ltd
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

import os
import pytest
import numpy as np
import pytest

import mindspore as ms
from mindspore import context, nn, Tensor, ops
from mindspore.common.np_dtype import bfloat16
np.random.seed(0)

class GeluNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.gelu = ops.GeLU()

    def construct(self, x):
        return self.gelu(x)


def npgelu(inputx, dtype=np.float32):
    x = inputx.astype(np.float32)
    y = 0.5 * x * (1.0 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x * x * x)))
    return y.astype(dtype)


def gelu_net(x_shape, ms_dtype, np_dtype):
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})
    x = np.random.random(x_shape)

    net = GeluNet()

    gelu_out = net(Tensor(x, dtype=ms_dtype))
    gelu_out = gelu_out.astype(ms.float32)
    gelu_out_np = npgelu(x, dtype=np_dtype)
    gelu_out_np = gelu_out_np.astype(np.float32)
    np.testing.assert_allclose(gelu_out.asnumpy(), gelu_out_np, rtol=0.01, atol=0.01)

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('x_shape', [[8, 1024], [1024,55296]])
@pytest.mark.parametrize('ms_dtype', [ms.float16])
@pytest.mark.parametrize('np_dtype', [np.float16])
def test_gelu_fp16(x_shape, ms_dtype, np_dtype):
    """
    Feature: test gelu operator in graph mode.
    Description: test gelu.
    Expectation: the result is correct
    """
    gelu_net(x_shape, ms_dtype, np_dtype)

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.parametrize('x_shape', [[8, 1024], [1024,55296]])
@pytest.mark.parametrize('ms_dtype', [ms.bfloat16])
@pytest.mark.parametrize('np_dtype', [bfloat16])
def test_gelu_bf16(x_shape, ms_dtype, np_dtype):
    """
    Feature: test gelu operator in graph mode.
    Description: test gelu.
    Expectation: the result is correct
    """
    gelu_net(x_shape, ms_dtype, np_dtype)

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('x_shape', [[8, 1024], [1024,55296]])
@pytest.mark.parametrize('ms_dtype', [ms.float32])
@pytest.mark.parametrize('np_dtype', [np.float32])
def test_gelu_fp32(x_shape, ms_dtype, np_dtype):
    """
    Feature: test gelu operator in graph mode.
    Description: test gelu.
    Expectation: the result is correct
    """
    gelu_net(x_shape, ms_dtype, np_dtype)
