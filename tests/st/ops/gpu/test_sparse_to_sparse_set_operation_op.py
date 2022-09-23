import numpy as np
import pytest
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops.operations.sparse_ops import SparseToSparseSetOperation


class NetSparseToSparseSetOperation(nn.Cell):
    def __init__(self, operation, validate):
        super(NetSparseToSparseSetOperation, self).__init__()
        self.sparse_to_sparse_set_operation = SparseToSparseSetOperation(
            set_operation=operation, validate_indices=validate)

    def construct(self, x1_indices, x1_values,x1_shape,x2_indices, x2_values,x2_shape):
        return self.sparse_to_sparse_set_operation(x1_indices, x1_values,x1_shape,x2_indices, x2_values,x2_shape)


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


def test_sparse_to_sparse_set_operation_a_b():
    """
    Feature:  sparse to sparse set operation
    Description: test case for SparseToSparseSetOperation of int64
    Expectation: The result are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    x1_indices = Tensor(np.array([
        [0,1],
        [0,2],
        [1,0],
        [1,1],
        [1,2],
        [2,0],
        [2,1],
        [2,2]
    ]).astype(np.int64))
    x1_values = Tensor(np.array([
        2,1,12,13,15,25,28,26
    ]).astype(np.int32))
    x1_shape = Tensor(np.array([
        3, 3
    ]).astype(np.int64))
    x2_indices = Tensor(np.array([
        [0,2],
        [1,0],
        [1,1],
        [2,0],
        [2,1],
        [2,2]
    ]).astype(np.int64))
    x2_values = Tensor(np.array([
        1,12,15,26,28,27
    ]).astype(np.int32))
    x2_shape = Tensor(np.array([
        3, 3
    ]).astype(np.int64))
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
    net = NetSparseToSparseSetOperation("a-b", True)
    output = net(x1_indices,x1_values,x1_shape,x2_indices,x2_values,x2_shape)
    output_indice = output[0]
    output_value = output[1]
    output_shape = output[2]
    cmp(output_indice, indice_expect)
    cmp(output_value, values_expect)
    cmp(output_shape, shape_expect)

def test_sparse_to_sparse_set_operation_union():
    """
    Feature:  sparse to sparse set operation
    Description: test case for SparseToSparseSetOperation of int64
    Expectation: The result are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    x1_indices = Tensor(np.array([
        [0,1],
        [0,2],
        [1,0],
        [1,1],
        [1,2],
        [2,0],
        [2,1],
        [2,2]
    ]).astype(np.int64))
    x1_values = Tensor(np.array([
        2,1,12,13,15,25,28,26
    ]).astype(np.int32))
    x1_shape = Tensor(np.array([
        3, 3
    ]).astype(np.int64))
    x2_indices = Tensor(np.array([
        [1,0],
        [1,1],
        [2,0],
        [2,1],
        [2,2]
    ]).astype(np.int64))
    x2_values = Tensor(np.array([
        12,15,26,28,26
    ]).astype(np.int32))
    x2_shape = Tensor(np.array([
        3, 3
    ]).astype(np.int64))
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
    net = NetSparseToSparseSetOperation("union", True)
    output = net(x1_indices,x1_values,x1_shape,x2_indices,x2_values,x2_shape)
    output_indice = output[0]
    output_value = output[1]
    output_shape = output[2]
    cmp(output_indice, indice_expect)
    cmp(output_value, values_expect)
    cmp(output_shape, shape_expect)

def test_sparse_to_sparse_set_operation_intersection():
    """
    Feature:  sparse to sparse set operation
    Description: test case for SparseToSparseSetOperation of int64
    Expectation: The result are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    x1_indices = Tensor(np.array([
        [0,1],
        [0,2],
        [1,0],
        [1,1],
        [1,2],
        [2,0],
        [2,1],
        [2,2]
    ]).astype(np.int64))
    x1_values = Tensor(np.array([
        2,1,12,13,15,25,28,26
    ]).astype(np.int32))
    x1_shape = Tensor(np.array([
        3, 3
    ]).astype(np.int64))
    x2_indices = Tensor(np.array([
        [0,1],
        [1,0],
        [1,1],
        [2,0],
        [2,1],
        [2,2]
    ]).astype(np.int64))
    x2_values = Tensor(np.array([
        1,12,15,26,28,26
    ]).astype(np.int32))
    x2_shape = Tensor(np.array([
        3, 3
    ]).astype(np.int64))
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
    net = NetSparseToSparseSetOperation("a-b", True)
    output = net(x1_indices,x1_values,x1_shape,x2_indices,x2_values,x2_shape)
    output_indice = output[0]
    output_value = output[1]
    output_shape = output[2]
    cmp(output_indice, indice_expect)
    cmp(output_value, values_expect)
    cmp(output_shape, shape_expect)
    