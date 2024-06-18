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


import numpy as np
import pytest
from mindspore import ops

from mindspore.ops.operations._infer_ops import GeGlu
from mindspore import Tensor, jit, JitConfig
from tests.st.utils import test_utils


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)

def generate_expect_output(x, dim, approximate):
    input_x, gate = x.chunk(2, dim)
    output_gelu = ops.gelu(gate, approximate)
    y = input_x * output_gelu
    return y, output_gelu

@test_utils.run_with_cell
def geglu_forward_func(x, dim, approximate):
    net = GeGlu(dim, approximate)
    return net(x)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.parametrize('mode', ['GE', 'KBK', 'pynative'])
@pytest.mark.parametrize('approximate', ['none', 'tanh'])
def test_geglu_static_shape(mode, approximate):
    """
    Feature: Test geglu with static shape in graph and pynative mode.
    Description: test _infer_ops.GeGlu
    Expectation: return the correct value.
    """
    x = Tensor(generate_random_input((2, 3, 4, 5), np.float32))
    dim = 2
    if mode == 'pynative':
        out, out_gelu = geglu_forward_func(x, dim, approximate)
    elif mode == 'KBK':
        out, out_gelu = (jit(geglu_forward_func, jit_config=JitConfig(jit_level="O0")))\
            (x, dim, approximate)
    else:
        out, out_gelu = (jit(geglu_forward_func, jit_config=JitConfig(jit_level="O2")))\
            (x, dim, approximate)

    expect_out, expect_out_gelu = generate_expect_output(x, dim, approximate)

    assert np.allclose(expect_out.asnumpy(), out.asnumpy(), rtol=1e-4, atol=1e-4)
    assert np.allclose(expect_out_gelu.asnumpy(), out_gelu.asnumpy(), rtol=1e-4, atol=1e-4)
