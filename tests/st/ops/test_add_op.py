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

import mindspore as ms
from mindspore import context, nn, Tensor, ops
from mindspore.common.np_dtype import bfloat16

class AddNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.addop = ops.Add()

    def construct(self, x1, x2):
        return self.addop(x1, x2)


def npadd(inputx1, inputx2, dtype=np.float32):
    x1= inputx1.astype(np.float32)
    x2= inputx2.astype(np.float32)
    y = x1 + x2
    return y.astype(dtype)


def npadd_int(inputx1, inputx2):
    return inputx1 + inputx2


def msdtype_to_npdtype(ms_dtype):
    np_dtype = None
    if ms_dtype == ms.float16:
        np_dtype = np.float16
    elif ms_dtype == ms.bfloat16:
        np_dtype = bfloat16
    elif ms_dtype == ms.float32:
        np_dtype = np.float32
    elif ms_dtype == ms.int32:
        np_dtype = np.int32
    elif ms_dtype == ms.int64:
        np_dtype = np.int64
    return np_dtype


def add_net(x1_shape, x2_shape, ms_dtype):
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})

    x1 = np.random.random(x1_shape).astype(np.float32)
    x2 = np.random.random(x2_shape).astype(np.float32)

    net = AddNet()
    input1 = Tensor(x1, dtype=ms_dtype)
    input2 = Tensor(x2, dtype=ms_dtype)
    add_out = net(input1, input2)
    add_out = add_out.astype(ms.float32)
    np_dtype = msdtype_to_npdtype(ms_dtype)
    add_out_np = npadd(x1, x2, dtype=np_dtype)
    add_out_np = add_out_np.astype(np.float32)
    assert np.allclose(add_out.asnumpy(), add_out_np, 0.01, 0.01)


def add_net_int(x1_shape, x2_shape, ms_dtype):
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})

    x1 = np.random.randint(100, size=x1_shape)
    x2 = np.random.randint(100, size=x2_shape)

    net = AddNet()
    add_out = net(Tensor(x1, dtype=ms_dtype), Tensor(x2, dtype=ms_dtype))
    np_dtype = msdtype_to_npdtype(ms_dtype)
    add_out_np = npadd_int(x1.astype(np_dtype), x2.astype(np_dtype))
    assert np.allclose(add_out.asnumpy(), add_out_np, 0.01, 0.01)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.parametrize("inputs_shape", [[(4, 1, 11264), (4, 1, 11264)],
                                          [(4, 6912), (6912)],
                                          [(4, 1, 6912), (1, 4, 6912)]])
@pytest.mark.parametrize('ms_dtype', [ms.float16, ms.float32])
def test_add_float(inputs_shape, ms_dtype):
    """
    Feature: test add operator in graph mode.
    Description: test add float.
    Expectation: the result is correct
    """
    x1_shape = inputs_shape[0]
    x2_shape = inputs_shape[1]
    add_net(x1_shape, x2_shape, ms_dtype)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
@pytest.mark.parametrize("inputs_shape", [[(4, 1, 11264), (4, 1, 11264)],
                                          [(4, 6912), (6912)],
                                          [(4, 1, 6912), (1, 4, 6912)]])
@pytest.mark.parametrize('ms_dtype', [ms.bfloat16])
def test_add_bfloat16(inputs_shape, ms_dtype):
    """
    Feature: test add operator in graph mode.
    Description: test add float.
    Expectation: the result is correct
    """
    x1_shape = inputs_shape[0]
    x2_shape = inputs_shape[1]
    add_net(x1_shape, x2_shape, ms_dtype)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.parametrize("inputs_shape", [[(4, 1, 11264), (4, 1, 11264)],
                                          [(4, 6912), (6912)],
                                          [(4, 1, 6912), (1, 4, 6912)]])
@pytest.mark.parametrize('ms_dtype', [ms.int32, ms.int64])
def test_add_int(inputs_shape, ms_dtype):
    """
    Feature: test add operator in graph mode.
    Description: test add int.
    Expectation: the result is correct
    """
    x1_shape = inputs_shape[0]
    x2_shape = inputs_shape[1]
    add_net_int(x1_shape, x2_shape, ms_dtype)