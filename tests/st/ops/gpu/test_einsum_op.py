# Copyright 2021 Huawei Technologies Co., Ltd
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
import mindspore.ops.operations as P
from mindspore import Tensor
from mindspore.ops.operations import _grad_ops as G

class Einsum(nn.Cell):
    def __init__(self, equation):
        super().__init__()
        self.einsum = P.Einsum(equation)

    def construct(self, *inputs):
        out = self.einsum(inputs)
        return out
class EinsumGrad(nn.Cell):
    def __init__(self, equation):
        super().__init__()
        self.einsum_grad = G.EinsumGrad(equation)
    def construct(self, *inputs):
        num = len(inputs)
        inp_data = inputs[0:num - 1]
        dout = inputs[num - 1 : num]
        dx = self.einsum_grad(inp_data, dout)
        return dx

def EinsumTest(nptype, loss):
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    test_cases = [["abcd->dacb", [[2,3,5,6]]],
                  ["ijk->ik", [[1,2,5]]],
                  ["ij,ij->", [[2,3], [2,3]]],
                  ["ij,kl->ijkl", [[1,2], [3,4]]],
                  ["...ab, ...->ba", [[2, 5, 7], [2]]],
                  ["ij,jk->ik", [[3,2], [2,3]]]
                 ]
    for idx in range(len(test_cases)):
        equation = test_cases[idx][0]
        shapes = test_cases[idx][1]
        inp_data = []
        for cur_shape in shapes:
            cur_data = np.random.randn(*cur_shape).astype(nptype)
            inp_data.append(Tensor(cur_data))
        net = Einsum(equation)
        ms_out = net(*inp_data)
        np_out = np.einsum(equation, *inp_data)
        assert np.allclose(ms_out.asnumpy(), np_out, loss, loss)
        np_dout = np.random.randn(*np_out.shape).astype(nptype)
        grad_net = EinsumGrad(equation)
        ms_dx = grad_net(*inp_data, Tensor(np_dout))
        print(ms_dx)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_batchtospace_graph_float32():
    EinsumTest(np.float32, 1e-4, 1e-4)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_batchtospace_graph_float16():
    EinsumTest(np.float16, 1e-3, 1e-3)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_batchtospace_graph_float64():
    EinsumTest(np.float64, 1e-5, 1e-5)
