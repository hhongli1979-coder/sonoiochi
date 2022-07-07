# Copyright 2022 Huawei Technologies Co., Ltd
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

import mindspore as ms
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops.operations._grad_ops import SparseFillEmptyRowsGrad


def sparse_fill_empty_rows_grad_cmp(inputs, outputs):
    indices = inputs[0]
    values = inputs[1]
    out_me = method_me(indices, values)
    d_defaultvalue = outputs[0]
    d_values = outputs[1]
    np.testing.assert_allclose(out_me[0], d_values, rtol=0)
    np.testing.assert_allclose(out_me[1], d_defaultvalue, rtol=0)


def method_me(reverse_map, grad_value):
    fillgrad = SparseFillEmptyRowsGrad()
    out = fillgrad(Tensor(reverse_map), Tensor(grad_value))
    res = [out[0].asnumpy(), out[1].asnumpy()]
    return res


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_sfer_grad_pynative():
    """
    Feature: test_sfer_grad_pynative.
    Description: test cases for functional func.
    Expectation: match to tf benchmark.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    reverse_map = np.array([2, 0, 4, 3])
    grad_value = np.array([3, 50, 4, 5, 7, 50])
    inputs = (reverse_map, grad_value)
    output_d_value = Tensor([100], dtype=ms.int64).asnumpy()
    output_d_defaultvalue = Tensor([4, 3, 7, 5], dtype=ms.int32).asnumpy()
    output = (output_d_value, output_d_defaultvalue)
    sparse_fill_empty_rows_grad_cmp(inputs, output)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_sfer_grad_graph():
    """
    Feature: test_sfer_grad_graph.
    Description: test cases for Graph mode.
    Expectation: raise TypeError.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    reverse_map = np.array([2, 0, 4, 3]).astype(np.int64)
    grad_value = np.array([3, 50, 4, 5, 7, 50]).astype(np.int32)
    inputs = (reverse_map, grad_value)
    output_d_value = Tensor([100], dtype=ms.int32).asnumpy()
    output_d_defaultvalue = Tensor([4, 3, 7, 5], dtype=ms.int32).asnumpy()
    output = (output_d_value, output_d_defaultvalue)
    sparse_fill_empty_rows_grad_cmp(inputs, output)
