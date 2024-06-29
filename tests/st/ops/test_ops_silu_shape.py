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
import pytest
import os
import numpy as np
import mindspore as ms
from mindspore import ops
from mindspore.ops import silu
from mindspore.nn import Cell
from mindspore.ops.composite import GradOperation
from mindspore import JitConfig
import torch
import torch_npu

def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)

class Grad(Cell):
    def __init__(self, network):
        super(Grad, self).__init__()
        self.network = network
        self.grad = GradOperation(get_all=True, sens_param=True)

    def construct(self, *inputs):
        return self.grad(self.network)(*inputs)


class SiLU(Cell):
    def __init__(self, ):
        super(SiLU, self).__init__()

    def construct(self, input):
        return silu(input)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
@pytest.mark.parametrize('shape', [(64, 896, 32, 32), (64, 896, 64, 64), (64, 1792), (64, 448, 32, 32),
                                   (64, 448, 16, 16),(64, 896, 16, 16)])
@pytest.mark.parametrize('dtype', [np.float16])
def test_ops_silu_forward(mode, shape, dtype):
    """
    Feature: Pyboost function.
    Description: Test function silu forward.
    Expectation: Correct result.
    """
    ms.context.set_context(mode=mode)
    x = generate_random_input(shape, dtype)
    pt_x = torch.from_numpy(x).npu().to(torch.float16)
    pt_x.requires_grad = True
    silu = SiLU()
    jitconfig = JitConfig(jit_level="O0")
    silu.set_jit_config(jitconfig)
    output = silu(ms.Tensor(x))
    expect = torch.nn.functional.silu(pt_x)

    silu_grad = Grad(silu)
    silu_grad.set_jit_config(jitconfig)
    dx = generate_random_input(shape, dtype)
    pt_dx = torch.from_numpy(dx).npu().to(torch.float16)

    expect.backward(pt_dx)
    x_grad = pt_x.grad.detach().cpu().numpy()
    actual_grad = silu_grad(ms.Tensor(x), ms.Tensor(dx))
    np.testing.assert_allclose(output.asnumpy(), expect.detach().cpu().numpy(), rtol=1e-3)
    np.testing.assert_allclose(actual_grad[0].asnumpy(), x_grad, rtol=1e-3)