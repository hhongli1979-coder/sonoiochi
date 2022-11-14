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
from mindspore.ops.operations.sparse_ops import SparseFillEmptyRows


def sparse_fill_empty_rows_cmp(inputs):
    indices = inputs[0]
    values = inputs[1]
    dense_shape = inputs[2]
    default_value = inputs[3]
    out_me = method_me(indices, values, dense_shape, default_value)
    _out_indices = Tensor([[0, 0], [1, 0], [1, 3], [2, 4], [3, 2], [3, 5], [4, 4], [5, 0]], dtype=ms.int64).asnumpy()
    out_values = Tensor([-1, 1, 2, 3, 4, 5, 6, -1], dtype=ms.int32).asnumpy()
    indicator_map = Tensor([True, False, False, False, False, True]).asnumpy()
    reverse_index_map = Tensor([4, 1, 3, 6, 2, 5]) .asnumpy()
    np.testing.assert_allclose(out_me[0], _out_indices, rtol=0)
    np.testing.assert_allclose(out_me[1], out_values, rtol=0)
    np.testing.assert_allclose(out_me[2], indicator_map, rtol=0)
    np.testing.assert_allclose(out_me[3], reverse_index_map, rtol=0)


def method_me(indices, values, dense_shape, default_value):
    fill = SparseFillEmptyRows()
    out = fill(Tensor(indices), Tensor(values), Tensor(dense_shape), Tensor(default_value))
    res = [out[0].asnumpy(), out[1].asnumpy(), out[2].asnumpy(), out[3].asnumpy()]
    return res


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_sfer_pynative():
    """
    Feature: test_sfer_pynative.
    Description: test cases for functional func.
    Expectation: match to tf benchmark.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    indices = np.array([[3, 2], [1, 0], [2, 4], [4, 4], [1, 3], [3, 5]])
    values = np.array([4, 1, 3, 6, 2, 5])
    dense_shape = np.array([6, 6])
    default_value = np.array([-1])
    inputs = (indices, values, dense_shape, default_value)
    sparse_fill_empty_rows_cmp(inputs)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_sfer_graph():
    """
    Feature: test_sfer_graph.
    Description: test cases for dynamic shape.
    Expectation: raise TypeError.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    indices = np.array([[3, 2], [1, 0], [2, 4], [4, 4], [1, 3], [3, 5]])
    values = np.array([4, 1, 3, 6, 2, 5])
    dense_shape = np.array([6, 6])
    default_value = np.array([-1])
    inputs = (indices, values, dense_shape, default_value)
    sparse_fill_empty_rows_cmp(inputs)
