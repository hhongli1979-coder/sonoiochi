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
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops.operations import sparse_ops as P
import mindspore.common.dtype as mstype
#import pdb
#pdb.set_trace()

context.set_context(mode=context.GRAPH_MODE, device_target="CPU")


class Net(nn.Cell):
    def __init__(self, binary_output, minlength, maxlength):
        super(Net, self).__init__()
        self.sparse_bincount = P.SparseBincount(binary_output=binary_output, \
                                            minlength=minlength, maxlength=maxlength)

    def construct(self, values, weights, axis):
        out = self.sparse_bincount(values, weights, axis)
        return out


def compare_results(result, expect):
    indices_result = result[0].asnumpy()
    values_result = result[1].asnumpy()
    dense_shape_result = result[2].asnumpy()
    assert indices_result.shape == expect[0].asnumpy().shape
    assert np.allclose(indices_result, expect[0].asnumpy())
    assert values_result.dtype == expect[0].asnumpy().dtype
    assert values_result.shape == expect[1].asnumpy().shape
    assert np.allclose(values_result, expect[1].asnumpy())
    assert dense_shape_result.shape == expect[2].asnumpy().shape
    assert np.allclose(dense_shape_result, expect[2].asnumpy())


def sparse_bincount_valuecheck(v_type, w_type):
    values = Tensor([[10, 20, 30, 20], [11, 101, 11, 10001]], dtype=v_type)
    #weights = Tensor([2, 5, 1, 0, 4, 2, 2, 2], dtype=mstype.float32)
    weights = Tensor([], dtype=mstype.float32)
    sparse_bincount = Net(binary_output=False, minlength=-1, maxlength=-1)
    axis = Tensor(np.array(-1), mstype.int32)
    #axis = Tensor([1], dtype=mstype.int32)
    op_output = sparse_bincount(values, weights, axis)
    expect_indices = Tensor([[1, 0], [1, 1], [2, 3], [2, 7], [2, 8], [3, 2]], dtype=mstype.int64)
    expect_values = Tensor([1, 4, 2, 2, 1, 7], dtype=w_type)

    print(expect_values)
    expect_shape = Tensor([5, 9], dtype=mstype.int64)
    expected_output = (expect_indices, expect_values, expect_shape)
    compare_results(op_output, expected_output)

    #Test with float values for weights
    values = Tensor([[10, 20, 30, 20], [11, 101, 11, 10001]], dtype=v_type)
    #weights = Tensor([2.2, 5.7, 1, 0, 4.6, 2, 2, 2], dtype=mstype.float32)
    weights = Tensor([], dtype=mstype.float32)
    #axis = Tensor(np.array(-1), mstype.int32)
    axis = Tensor([1], dtype=mstype.int32)
    sparse_bincount = Net(binary_output=False, minlength=-1, maxlength=-1)
    op_output = sparse_bincount(values, weights, axis)
    expect_indices = Tensor([[1, 0], [1, 1], [2, 3], [2, 7], [2, 8], [3, 2]], dtype=mstype.int64)
    expect_values = Tensor([2.2, 4.6, 2, 2, 1, 7.7], dtype=mstype.float32)
    expect_shape = Tensor([5, 9], dtype=mstype.int64)
    expected_output = (expect_indices, expect_values, expect_shape)
    compare_results(op_output, expected_output)

    #Test with 1D data
    values = Tensor([[10, 20, 30, 20], [11, 101, 11, 10001]], dtype=v_type)
    #weights = Tensor([2, 4, 1, 0, 4, 2, 2, 2], dtype=mstype.int32)
    weights = Tensor([], dtype=mstype.float32)
    #axis = Tensor(np.array(-1), mstype.int32)
    axis = Tensor([1], dtype=mstype.int32)
    sparse_bincount = Net(binary_output=False, minlength=-1, maxlength=-1)
    op_output = sparse_bincount(values, weights, axis)
    expect_indices = Tensor([[0], [2], [8]], dtype=mstype.int64)
    expect_values = Tensor([1, 1, 2], dtype=w_type)
    expect_shape = Tensor([9], dtype=mstype.int64)
    expected_output = (expect_indices, expect_values, expect_shape)
    compare_results(op_output, expected_output)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_sparsebincount_checkvalue_difftypes():
    """
    Feature: SparseBincount cpu op
    Description: Test output for the op
    Expectation: Output matching expected values
    """
    values_types = (mstype.int32, mstype.int64)
    weights_types = (mstype.int32, mstype.int64)
    for v_type in values_types:
        for w_type in weights_types:
            sparse_bincount_valuecheck(v_type, w_type)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_sparsebincount_checkvalue_maxvalue():
    """
    Feature: SparseBincount cpu op
    Description: Test output for the op with maxvalue input
    Expectation: Output matching expected values
    """
    values = Tensor([[10, 20, 30, 20], [11, 101, 11, 10001]], dtype=mstype.int64)
    #weights = Tensor([2, 4, 1, 0, 4, 2, 2, 2], dtype=mstype.int32)
    weights = Tensor([], dtype=mstype.int32)
    #axis = Tensor(np.array(-1), mstype.int32)
    axis = Tensor([1], dtype=mstype.int32)
    sparse_bincount = Net(binary_output=False, minlength=-1, maxlength=4)
    op_output = sparse_bincount(values, weights, axis)
    expect_indices = Tensor([[0, 10], [0, 20], [0, 30], [0, 11], [0, 101]], dtype=mstype.int64)
    expect_values = Tensor([1, 2, 1, 2, 1], dtype=mstype.int64)
    expect_shape = Tensor([2, 1002], dtype=mstype.int64)
    expected_output = (expect_values, expect_shape)
    compare_results(op_output, expected_output)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_sparsebincount_value_type_error():
    """
    Feature: SparseBincount cpu op
    Description: Test output for unsupported type or value bounds
    Expectation: Raises corresponding errors

    with pytest.raises(TypeError):
        values = Tensor([[10, 20, 30, 20], [11, 101, 11, 10001]], dtype=mstype.float32)
        weights = Tensor([], dtype=mstype.int32)
        #weights = Tensor([2, 4, 1, 0, 4, 2, 2, 2], dtype=mstype.int32)
        axis = Tensor(np.array(-1), mstype.int32)
        #axis = Tensor([1], dtype=mstype.int32)
        sparse_bincount = Net(binary_output=False, minlength=-1, maxlength=-1)
        sparse_bincount(values, weights, axis)

    with pytest.raises(TypeError):
        values = Tensor([[10, 20, 30, 20], [11, 101, 11, 10001]], dtype=mstype.int64)
        weights = Tensor([], dtype=mstype.int32)
        axis = Tensor(np.array(-1), mstype.int32)
        #axis = Tensor([1], dtype=mstype.int32)
        sparse_bincount = Net(binary_output=2, minlength=-1, maxlength=-1)
        sparse_bincount(values, weights, axis)

    #Number of values must be equal to first dimension of indices
    with pytest.raises(ValueError):
        values = Tensor([[10, 20, 30, 20], [11, 101, 11, 10001]], dtype=mstype.int64)
        weights = Tensor([], dtype=mstype.int32)
        axis = Tensor(np.array(-1), mstype.int32)
        #axis = Tensor([1], dtype=mstype.int32)
        sparse_bincount = Net(binary_output=False, minlength=-1, maxlength=-1)
        sparse_bincount(values, weights, axis)

    #Number of dimensions in dense shape must be equal to second dimension of indices
    with pytest.raises(ValueError):
        values = Tensor([[10, 20, 30, 20], [11, 101, 11, 10001]], dtype=mstype.int64)
        weights = Tensor([], dtype=mstype.int32)
        axis = Tensor(np.array(-1), mstype.int32)
        #axis = Tensor([1], dtype=mstype.int32)
        sparse_bincount = Net(binary_output=False, minlength=-1, maxlength=-1)
        sparse_bincount(values, weights, axis)


    #Number of weights is not equal to number of values
    with pytest.raises(RuntimeError):
        values = Tensor([[10, 20, 30, 20], [11, 101, 11, 10001]], dtype=mstype.int64)
        weights = Tensor([2, 4, 1, 0, 4, 2, 2, 2], dtype=mstype.int32)
        #weights = Tensor([], dtype=mstype.int32)
        #axis = Tensor(np.array(-1), mstype.int32)
        axis = Tensor([1], dtype=mstype.int32)
        sparse_bincount = Net(binary_output=False, minlength=-1, maxlength=-1)
        sparse_bincount(values, weights, axis)
    """

    #Number of weights is not equal to number of values
    with pytest.raises(RuntimeError):
        values = Tensor([10, 20, 30, 20], dtype=mstype.int64)
        weights = Tensor([2, 4, 1, 0, 4, 2], dtype=mstype.int32)
        #weights = Tensor([], dtype=mstype.int32)
        #axis = Tensor(np.array(-1), mstype.int32)
        axis = Tensor([1], dtype=mstype.int32)
        sparse_bincount = Net(binary_output=False, minlength=-1, maxlength=-1)
        sparse_bincount(values, weights, axis)


test_sparsebincount_checkvalue_maxvalue()
