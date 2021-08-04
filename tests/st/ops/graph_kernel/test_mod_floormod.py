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
from mindspore import Tensor
from mindspore.ops import operations as P


class FloorModNet(nn.Cell):
    def __init__(self):
        super(FloorModNet, self).__init__()
        self.floor_mod = P.FloorMod()

    def construct(self, x, y):
        return self.floor_mod(x, y)

class ModNet(nn.Cell):
    def __init__(self):
        super(ModNet, self).__init__()
        self.mod = P.Mod()

    def construct(self, x, y):
        return self.mod(x, y)

def get_output(net, inp1, inp2, enable_graph_kernel=False):
    context.set_context(enable_graph_kernel=enable_graph_kernel, save_graphs=True)
    output = net()(inp1, inp2)
    return output

def basic_test(net, datatype):
    inp1 = Tensor(np.random.randint(1, 10, (2, 3)).astype(datatype))
    inp2 = Tensor(np.random.randint(1, 5, (2, 3)).astype(datatype))
    expect = get_output(net, inp1, inp2, False)
    output = get_output(net, inp1, inp2, True)
    expect_np = expect.asnumpy().copy()
    output_np = output.asnumpy().copy()
    assert np.allclose(expect_np, output_np, 1.e-4, 1.e-7)

    inp3 = Tensor(np.random.randint(1, 10, (2, 1, 1, 4, 9)).astype(datatype))
    inp4 = Tensor(np.random.randint(1, 5, (2, 3, 4, 4, 9)).astype(datatype))
    expect = get_output(net, inp3, inp4, False)
    output = get_output(net, inp3, inp4, True)
    expect_np = expect.asnumpy().copy()
    output_np = output.asnumpy().copy()
    assert np.allclose(expect_np, output_np, 1.e-4, 1.e-7)

    inp5 = Tensor(np.array(768).astype(datatype))
    inp6 = Tensor(np.array(3072.5).astype(datatype))
    expect = get_output(net, inp5, inp6, False)
    output = get_output(net, inp5, inp6, True)
    expect_np = expect.asnumpy().copy()
    output_np = output.asnumpy().copy()
    assert np.allclose(expect_np, output_np, 1.e-4, 1.e-7)

    inp7 = Tensor(np.random.randint(1, 10, (2, 1, 3)).astype(datatype))
    inp8 = Tensor(np.random.randint(1, 5, (1, 2, 1)).astype(datatype))
    expect = get_output(net, inp7, inp8, False)
    output = get_output(net, inp7, inp8, True)
    expect_np = expect.asnumpy().copy()
    output_np = output.asnumpy().copy()
    assert np.allclose(expect_np, output_np, 1.e-4, 1.e-7)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_gpu_fp16():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    basic_test(FloorModNet, np.float16)
    basic_test(ModNet, np.float16)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_gpu_fp32():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    basic_test(FloorModNet, np.float32)
    basic_test(ModNet, np.float32)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_gpu_fp64():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    basic_test(FloorModNet, np.float64)
    basic_test(ModNet, np.float64)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_gpu_int32():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    basic_test(FloorModNet, np.int32)
    basic_test(ModNet, np.int32)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_gpu_int64():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    basic_test(FloorModNet, np.int64)
    basic_test(ModNet, np.int64)
