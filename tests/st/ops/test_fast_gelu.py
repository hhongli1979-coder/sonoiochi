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

def npgelu(inputx, dtype=np.float32):
    x = inputx.astype(np.float32)
    y = 0.5 * x * (1.0 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x * x * x)))
    return y.astype(dtype)

class FastGeluNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.fastgelu = ops.FastGeLU()

    def construct(self, x):
        return self.fastgelu(x)

def fastgelu_net(x_shape, ms_dtype, np_dtype):
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})
    x = np.random.random(x_shape)

    net = FastGeluNet()

    gelu_out = net(Tensor(x, dtype=ms_dtype))
    gelu_out = gelu_out.astype(ms.float32)
    gelu_out_np = npgelu(x, dtype=np_dtype)
    gelu_out_np = gelu_out_np.astype(np.float32)
    assert np.allclose(gelu_out.asnumpy(), gelu_out_np, 0.01, 0.01)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
def test_gelu_fp16():
    """
    Feature: test gelu operator in graph mode.
    Description: test gelu.
    Expectation: the result is correct
    """
    x_shape = [1024,55296]
    dtype = ms.float16
    np_dtype = np.float16
    fastgelu_net(x_shape, dtype, np_dtype)
