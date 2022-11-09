import numpy as np
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype  
import pytest
from mindspore.ops.operations.sparse_ops import DenseToSparseSetOperation

class NetDenseToSparseSetOperation(nn.Cell):
    def __init__(self, operation, validate):
        super(NetDenseToSparseSetOperation, self).__init__()
        self.dense_to_sparse_set_operation = DenseToSparseSetOperation(
            set_operation=operation, validate_indices=validate)

    def construct(self, set1, set2_indices, set2_values, set2_shape):
        return self.dense_to_sparse_set_operation(set1, set2_indices, set2_values, set2_shape)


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


def test_dense_to_sparse_set_operation_a_b():
    """
    Feature:  dense to sparse set operation
    Description: test case for DenseToSparseSetOperation of int32
    Expectation: The result are as expected
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    set1 = Tensor(np.array([
        [0, 2, 1],
        [12, 13, 15],
        [25, 28, 26]
    ]).astype(np.int32))

    set2_indices = Tensor(np.array([
        [0,1],
        [1,0],
        [1,1],
        [2,0],
        [2,1]
    ]).astype(np.int64))

    set2_values = Tensor(np.array(
        [2,12,13,25,28]).astype(np.int32))

    set2_shape = Tensor(np.array(
        [3,3]).astype(np.int64))

    indice_expect = Tensor(np.array(
        [[0,0],[0,1],[1,0],[2,0]]).astype(np.int64))

    values_expect = Tensor(np.array(
        [0,1,15,26]).astype(np.int32))

    shape_expect = Tensor(np.array(
        [3, 2]).astype(np.int64))
    net = NetDenseToSparseSetOperation("a-b", True)
    output = net(set1, set2_indices, set2_values, set2_shape)
    print("in a-b")
    output_indice = output[0]
    print (output_indice)
    output_value = output[1] 
    print (output_value)
    output_shape = output[2]
    print (output_shape)
    cmp(output_indice, indice_expect)
    cmp(output_value, values_expect)
    cmp(output_shape, shape_expect)


def test_dense_to_sparse_set_operation_b_a():
    """
    Feature:  dense to sparse set operation
    Description: test case for DenseToSparseSetOperation of int32
    Expectation: The result are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    set1 = Tensor(np.array([
        [0, 2, 1],
        [12, 13, 15],
        [25, 28, 26]
    ]).astype(np.int32))

    set2_indices = Tensor(np.array([
        [0,1],
        [0,2],
        [1,0],
        [1,1],
        [2,0],
        [2,1]
    ]).astype(np.int64))

    set2_values = Tensor(np.array(
        [2,3,12,13,25,28]).astype(np.int32))

    set2_shape = Tensor(np.array(
        [3,3]).astype(np.int64))

    indice_expect = Tensor(np.array(
        [[0,0]]
        ).astype(np.int64))

    values_expect = Tensor(np.array(
        [3]).astype(np.int32))

    shape_expect = Tensor(np.array(
        [3, 1]).astype(np.int64))
    net = NetDenseToSparseSetOperation("b-a", True)
    output = net(set1, set2_indices, set2_values, set2_shape)
    print("in b-a")
    output_indice = output[0]
    print (output_indice)
    output_value = output[1] 
    print (output_value)
    output_shape = output[2]
    print (output_shape)
    cmp(output_indice, indice_expect)
    cmp(output_value, values_expect)
    cmp(output_shape, shape_expect)

def test_dense_to_sparse_set_operation_intersection():
    """
    Feature:  dense to sparse set operation
    Description: test case for DenseToSparseSetOperation of int32
    Expectation: The result are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    set1 = Tensor(np.array([
        [0, 2, 1],
        [12, 13, 15],
        [25, 28, 26]
    ]).astype(np.int32))

    set2_indices = Tensor(np.array([
        [0,1],
        [1,0],
        [1,1],
        [2,0],
        [2,1]
    ]).astype(np.int64))

    set2_values = Tensor(np.array(
        [2,12,13,25,28]).astype(np.int32))

    set2_shape = Tensor(np.array(
        [3,3]).astype(np.int64))

    indice_expect = Tensor(np.array(
        [[0,0],[1,0],[1,1],[2,0],[2,1]]).astype(np.int64))

    values_expect = Tensor(np.array(
        [2,12,13,25,28]).astype(np.int32))

    shape_expect = Tensor(np.array(
        [3, 2]).astype(np.int64))
    net = NetDenseToSparseSetOperation("intersection", True)
    output = net(set1, set2_indices, set2_values, set2_shape)
    print("in a&b")
    output_indice = output[0]
    print (output_indice)
    output_value = output[1] 
    print (output_value)
    output_shape = output[2]
    print (output_shape)
    cmp(output_indice, indice_expect)
    cmp(output_value, values_expect)
    cmp(output_shape, shape_expect)

def test_dense_to_sparse_set_operation_union():
    """
    Feature:  dense to sparse set operation
    Description: test case for DenseToSparseSetOperation of int32
    Expectation: The result are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    set1 = Tensor(np.array([
        [0, 2, 1],
        [12, 13, 15],
        [25, 28, 26]
    ]).astype(np.int32))

    set2_indices = Tensor(np.array([
        [0,1],
        [1,0],
        [1,1],
        [2,0],
        [2,1]
    ]).astype(np.int64))

    set2_values = Tensor(np.array(
        [2,12,13,25,28]).astype(np.int32))

    set2_shape = Tensor(np.array(
        [3,3]).astype(np.int64))

    indice_expect = Tensor(np.array(
        [[0,0],[0,1],[0,2],
         [1,0],[1,1],[1,2],
         [2,0],[2,1],[2,2]]).astype(np.int64))

    values_expect = Tensor(np.array(
        [0,1,2,12,13,15,25,26,28]).astype(np.int32))

    shape_expect = Tensor(np.array(
        [3, 3]).astype(np.int64))
    net = NetDenseToSparseSetOperation("union", True)
    output = net(set1, set2_indices, set2_values, set2_shape)
    print("in a|b")
    output_indice = output[0]
    print (output_indice)
    output_value = output[1] 
    print (output_value)
    output_shape = output[2]
    print (output_shape)
    cmp(output_indice, indice_expect)
    cmp(output_value, values_expect)
    cmp(output_shape, shape_expect)
