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
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype


class NetAddcdiv(nn.Cell):
    def __init__(self):
        super(NetAddcdiv, self).__init__()
        self.Addcdiv = P.Addcdiv()

    def construct(self, input_data, x1, x2, value):

        return self.Addcdiv(input_data, x1, x2, value)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_addcdiv_float32_graph(type_s=np.float32):
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    input = Tensor(np.array([12]).astype(type_s))
    x1 = Tensor(np.array([7]).astype(type_s))
    x2 = Tensor(np.array([3]).astype(type_s))
    value = Tensor(np.array([37]).astype(type_s))
    net = NetAddcdiv()
    output = net(input, x1, x2, value)
    output_ms = output.asnumpy()
    expected_output = np.array([98.3333]).astype(type_s)
    error = np.ones(shape=output_ms.shape) * 10e-4
    diff = output_ms - expected_output
    type = output.asnumpy().dtype
    assert type == "float32"
    assert np.all(abs(diff) < error)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_addcdiv_float32_graph2(type_s=np.float32):
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    input = Tensor(np.array([1, 1, 1, 1]).astype(type_s))
    x1 = Tensor(np.array([1, 2, 3, 4]).astype(type_s))
    x2 = Tensor(np.array([4, 3, 2, 1]).astype(type_s))
    value = Tensor(np.array([1]).astype(type_s))
    net = NetAddcdiv()
    output = net(input, x1, x2, value)
    output_ms = output.asnumpy()
    expected_output = np.array([1.25, 1.6666667, 2.5, 5]).astype(type_s)
    error = np.ones(shape=output_ms.shape) * 10e-4
    diff = output_ms - expected_output
    type = output.asnumpy().dtype
    assert type == "float32"
    assert np.all(abs(diff) < error)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_addcdiv_float32_graph3(type_s=np.float32):
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    input = Tensor(np.array([[1, 2, 3], [2, 3, 4]]).astype(type_s))
    x1 = Tensor(np.array([2]).astype(type_s))
    x2 = Tensor(np.array([1, 5, 6]).astype(type_s))
    value = Tensor(np.array([2]).astype(type_s))
    net = NetAddcdiv()
    output = net(input, x1, x2, value)
    output_ms = output.asnumpy()
    expected_output = np.array(
        [[5.0000, 2.8000, 3.6667], [6.0000, 3.8000, 4.6667]]
    ).astype(type_s)
    error = np.ones(shape=output_ms.shape) * 10e-4
    diff = output_ms - expected_output
    type = output.asnumpy().dtype
    assert type == "float32"
    assert np.all(abs(diff) < error)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_addcdiv_float32_pynative(type_s=np.float32):
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    input = Tensor(np.array([12]).astype(type_s))
    x1 = Tensor(np.array([7]).astype(type_s))
    x2 = Tensor(np.array([3]).astype(type_s))
    value = Tensor(np.array([37]).astype(type_s))
    addcdiv = P.Addcdiv()
    output = addcdiv(input, x1, x2, value)
    output_ms = output.asnumpy()
    expected_output = np.array([98.3333]).astype(type_s)
    error = np.ones(shape=output_ms.shape) * 10e-4
    diff = output_ms - expected_output
    type = output.asnumpy().dtype
    assert type == "float32"
    assert np.all(abs(diff) < error)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_addcdiv_float16_graph3(type_s=np.float16):
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    input = Tensor(np.array([[1, 2, 3], [2, 3, 4]]).astype(type_s))
    x1 = Tensor(np.array([2]).astype(type_s))
    x2 = Tensor(np.array([1, 5, 6]).astype(type_s))
    value = Tensor(np.array([2]).astype(type_s))
    net = NetAddcdiv()
    output = net(input, x1, x2, value)
    output_ms = output.asnumpy()
    expected_output = np.array(
        [[5.0000, 2.8000, 3.6667], [6.0000, 3.8000, 4.6667]]
    ).astype(type_s)
    # [[5.0000, 2.8008, 3.6660],[6.0000, 3.8008, 4.6680]]
    error = np.ones(shape=output_ms.shape) * 10e-3
    diff = output_ms - expected_output
    type = output.asnumpy().dtype
    assert type == "float16"
    assert np.all(abs(diff) < error)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_addcdiv_float16_pynative(type_s=np.float16):
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    input = Tensor(np.array([12]).astype(type_s))
    x1 = Tensor(np.array([7]).astype(type_s))
    x2 = Tensor(np.array([3]).astype(type_s))
    value = Tensor(np.array([37]).astype(type_s))
    addcdiv = P.Addcdiv()
    output = addcdiv(input, x1, x2, value)
    output_ms = output.asnumpy()
    expected_output = np.array([98.3750]).astype(type_s)
    error = np.ones(shape=output_ms.shape) * 10e-3
    diff = output_ms - expected_output
    type = output.asnumpy().dtype
    assert type == "float16"
    assert np.all(abs(diff) < error)

<<<<<<< HEAD
=======


>>>>>>> 488144b97e5bc5d8e8085b2f6cd0cb04373427eb
@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_addcdiv_float64_graph3(type_s=np.float64):
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")

    input = Tensor(np.array([[1, 2, 3], [2, 3, 4]]).astype(type_s))
    x1 = Tensor(np.array([2]).astype(type_s))
    x2 = Tensor(np.array([1, 5, 6]).astype(type_s))
    value = Tensor(np.array([2]).astype(type_s))
    net = NetAddcdiv()
    output = net(input, x1, x2, value)
    output_ms = output.asnumpy()
    expected_output = np.array(
        [[5.0000, 2.8000, 3.6667], [6.0000, 3.8000, 4.6667]]
    ).astype(type_s)
    error = np.ones(shape=output_ms.shape) * 10e-5
    diff = output_ms - expected_output
    type = output.asnumpy().dtype
    assert type == "float64"
    assert np.all(abs(diff) < error)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_addcdiv_float64_pynative(type_s=np.float64):
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    input = Tensor(np.array([12]).astype(type_s))
    x1 = Tensor(np.array([7]).astype(type_s))
    x2 = Tensor(np.array([3]).astype(type_s))
    value = Tensor(np.array([37]).astype(type_s))
    addcdiv = P.Addcdiv()
    output = addcdiv(input, x1, x2, value)
    output_ms = output.asnumpy()
    expected_output = np.array([98.3333]).astype(type_s)
    error = np.ones(shape=output_ms.shape) * 10e-5
    diff = output_ms - expected_output
    type = output.asnumpy().dtype
    assert type == "float64"
    assert np.all(abs(diff) < error)
