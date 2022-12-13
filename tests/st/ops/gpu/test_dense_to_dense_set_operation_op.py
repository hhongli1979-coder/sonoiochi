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
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops.operations.sparse_ops import DenseToDenseSetOperation


class NetDenseToDenseSetOperation(nn.Cell):
    def __init__(self, operation, validate):
        super(NetDenseToDenseSetOperation, self).__init__()
        self.dense_to_dense_set_operation = DenseToDenseSetOperation(
            set_operation=operation, validate_indices=validate)

    def construct(self, set1, set2):
        return self.dense_to_dense_set_operation(set1, set2)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard

def cmp(output, expect):
    output_type = output.asnumpy().dtype
    expect_type = expect.asnumpy().dtype
    diff0 = output.asnumpy() - expect
    error0 = np.zeros(shape=expect.shape)
    assert np.all(diff0 == error0)
    assert output.shape == expect.shape
    assert output_type == expect_type


def test_dense_to_dense_set_operation_a_b():
    """
    Feature:  dense to dense set operation
    Description: test case for DenseToDenseSetOperation of int32
    Expectation: The result are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    set1 = Tensor(np.array([
        [0, 2, 1],
        [12, 13, 15],
        [25, 28, 26]
    ]).astype(np.int32))
    set2 = Tensor(np.array([
        [0, 0, 1],
        [12, 15, 0],
        [26, 28, 27]
    ]).astype(np.int32))
    indice_expect = Tensor(np.array([
        [0, 0],
        [1, 0],
        [2, 0]
    ]).astype(np.int64))
    values_expect = Tensor(np.array([
        2, 13, 25
    ]).astype(np.int32))
    shape_expect = Tensor(np.array([
        3, 1
    ]).astype(np.int64))
    net = NetDenseToDenseSetOperation("a-b", True)
    output = net(set1, set2)
    output_indice = output[0]
    output_value = output[1]
    output_shape = output[2]
    cmp(output_indice, indice_expect)
    cmp(output_value, values_expect)
    cmp(output_shape, shape_expect)


def test_dense_to_dense_set_operation_union():
    """
    Feature:  dense to dense set operation
    Description: test case for DenseToDenseSetOperation of int32
    Expectation: The result are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    set1 = Tensor(np.array([
        [0, 2, 1],
        [12, 13, 15],
        [25, 28, 26]
    ]).astype(np.int32))
    set2 = Tensor(np.array([
        [0, 0, 0],
        [12, 15, 0],
        [26, 28, 26]
    ]).astype(np.int32))
    indice_expect = Tensor(np.array([
        [0, 0],
        [0, 1],
        [0, 2],
        [1, 0],
        [1, 1],
        [1, 2],
        [1, 3],
        [2, 0],
        [2, 1],
        [2, 2]
    ]).astype(np.int64))
    values_expect = Tensor(np.array([
        0, 1, 2, 0, 12, 13, 15, 25, 26, 28
    ]).astype(np.int32))
    shape_expect = Tensor(np.array([
        3, 4
    ]).astype(np.int64))
    net = NetDenseToDenseSetOperation("union", True)
    output = net(set1, set2)
    output_indice = output[0]
    output_value = output[1]
    output_shape = output[2]
    cmp(output_indice, indice_expect)
    cmp(output_value, values_expect)
    cmp(output_shape, shape_expect)


def test_dense_to_dense_set_operation_intersection():
    """
    Feature:  dense to dense set operation
    Description: test case for DenseToDenseSetOperation of int32
    Expectation: The result are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    set1 = Tensor(np.array([
        [0, 2, 1],
        [12, 13, 15],
        [25, 28, 26]
    ]).astype(np.int32))
    set2 = Tensor(np.array([
        [0, 1, 0],
        [12, 15, 0],
        [26, 28, 26]
    ]).astype(np.int32))
    indice_expect = Tensor(np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
        [2, 0],
        [2, 1]
    ]).astype(np.int64))
    values_expect = Tensor(np.array([
        0, 1, 12, 15, 26, 28
    ]).astype(np.int32))
    shape_expect = Tensor(np.array([
        3, 2
    ]).astype(np.int64))
    net = NetDenseToDenseSetOperation("intersection", True)
    output = net(set1, set2)
    output_indice = output[0]
    output_value = output[1]
    output_shape = output[2]
    cmp(output_indice, indice_expect)
    cmp(output_value, values_expect)
    cmp(output_shape, shape_expect)
    