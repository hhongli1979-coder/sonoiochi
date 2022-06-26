import pytest
import numpy as np
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor, COOTensor
from mindspore.ops import functional as F
import mindspore.common.dtype as mstype


context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")


class SparseConcatNet(nn.Cell):
    def construct(self, axis, input_list, num):
        sp_input = []
        for i in range(0, num):
            sp_input.append(COOTensor(input_list[i*3], input_list[i*3+1], input_list[i*3+2]))
        return F.sparse_concat(axis, sp_input)


def judge_result_correct(result, expect):
    indices_result = result.indices.asnumpy()
    assert indices_result.dtype == expect[0].asnumpy().dtype
    assert indices_result.shape == expect[0].asnumpy().shape
    assert np.allclose(indices_result, expect[0].asnumpy())
    values_result = result.values.asnumpy()
    assert values_result.dtype == expect[1].asnumpy().dtype
    assert values_result.shape == expect[1].asnumpy().shape
    assert np.allclose(values_result, expect[1].asnumpy())
    assert np.allclose(result.shape, expect[2])


def sparse_concat_int(i_type, v_type):
    indices0 = Tensor([[0, 1], [1, 2]], dtype=i_type)
    values0 = Tensor([1, 2], dtype=v_type)
    shape0 = (3, 4)
    input0 = COOTensor(indices0, values0, shape0)
    indices1 = Tensor([[0, 0], [1, 1]], dtype=i_type)
    values1 = Tensor([3, 4], dtype=v_type)
    shape1 = (3, 4)
    input1 = COOTensor(indices1, values1, shape1)
    forward_net = SparseConcatNet()
    axis = 1
    #net run
    forward_output = forward_net(axis, (indices0, values0, shape0, indices1, values1, shape1), 2)
    expect_forward_output_indices = Tensor([[0, 1], [0, 4], [1, 2], [1, 5]], dtype=i_type)
    expect_forward_output_values = Tensor([1, 3, 2, 4], dtype=v_type)
    expect_forward_output_shape = (3, 8)
    expect_forward_output = (expect_forward_output_indices, expect_forward_output_values, expect_forward_output_shape)
    judge_result_correct(forward_output, expect_forward_output)
    #single op run
    forward_output = F.sparse_concat(axis, (input0, input1))
    judge_result_correct(forward_output, expect_forward_output)


    indices0 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values0 = Tensor([1, 2], dtype=v_type)
    shape0 = (3, 4)
    indices1 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values1 = Tensor([3, 4], dtype=v_type)
    shape1 = (3, 4)
    forward_net = SparseConcatNet()
    axis = 1
    #net run
    forward_output = forward_net(axis, (indices0, values0, shape0, indices1, values1, shape1), 2)
    expect_forward_output_indices = Tensor([[0, 1], [0, 2], [0, 5], [0, 6]], dtype=i_type)
    expect_forward_output_values = Tensor([1, 2, 3, 4], dtype=v_type)
    expect_forward_output_shape = (3, 8)
    expect_forward_output = (expect_forward_output_indices, expect_forward_output_values, expect_forward_output_shape)
    judge_result_correct(forward_output, expect_forward_output)


    indices0 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values0 = Tensor([1, 2], dtype=v_type)
    shape0 = (3, 4)
    indices1 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values1 = Tensor([3, 4], dtype=v_type)
    shape1 = (3, 4)
    indices2 = Tensor([[1, 1], [1, 2], [1, 3]], dtype=i_type)
    values2 = Tensor([5, 6, 7], dtype=v_type)
    shape2 = (3, 4)
    forward_net = SparseConcatNet()
    axis = 1
    #net run
    forward_output = forward_net(axis, (indices0, values0, shape0, \
                                 indices1, values1, shape1, indices2, values2, shape2), 3)
    expect_forward_output_indices = Tensor([[0, 1], [0, 2], [0, 5], [0, 6], [1, 9], [1, 10], [1, 11]], dtype=i_type)
    expect_forward_output_values = Tensor([1, 2, 3, 4, 5, 6, 7], dtype=v_type)
    expect_forward_output_shape = (3, 12)
    expect_forward_output = (expect_forward_output_indices, expect_forward_output_values, expect_forward_output_shape)
    judge_result_correct(forward_output, expect_forward_output)


    indices0 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values0 = Tensor([1, 2], dtype=v_type)
    shape0 = (3, 4)
    indices1 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values1 = Tensor([3, 4], dtype=v_type)
    shape1 = (3, 4)
    indices2 = Tensor([[1, 1], [1, 2], [1, 3]], dtype=i_type)
    values2 = Tensor([5, 6, 7], dtype=v_type)
    shape2 = (3, 4)
    forward_net = SparseConcatNet()
    axis = 1
    #net run
    forward_output = forward_net(axis, (indices2, values2, shape2, \
                                 indices1, values1, shape1, indices0, values0, shape0), 3)
    expect_forward_output_indices = Tensor([[0, 5], [0, 6], [0, 9], [0, 10], [1, 1], [1, 2], [1, 3]], dtype=i_type)
    expect_forward_output_values = Tensor([3, 4, 1, 2, 5, 6, 7], dtype=v_type)
    expect_forward_output_shape = (3, 12)
    expect_forward_output = (expect_forward_output_indices, expect_forward_output_values, expect_forward_output_shape)
    judge_result_correct(forward_output, expect_forward_output)


    indices0 = Tensor([[0, 0, 1], [1, 0, 2]], dtype=i_type)
    values0 = Tensor([1, 2], dtype=v_type)
    shape0 = (2, 3, 4)
    indices1 = Tensor([[0, 0, 1], [0, 2, 2]], dtype=i_type)
    values1 = Tensor([3, 4], dtype=v_type)
    shape1 = (2, 3, 4)
    indices2 = Tensor([[0, 1, 1], [0, 1, 2], [0, 1, 3]], dtype=i_type)
    values2 = Tensor([5, 6, 7], dtype=v_type)
    shape2 = (2, 3, 4)
    forward_net = SparseConcatNet()
    axis = 1
    #net run
    forward_output = forward_net(axis, (indices0, values0, shape0, \
                                 indices1, values1, shape1, indices2, values2, shape2), 3)
    expect_forward_output_indices = Tensor([[0, 0, 1], [0, 3, 1], [0, 5, 2], [0, 7, 1], [0, 7, 2], [0, 7, 3], [1, 0, 2]], dtype=i_type)
    expect_forward_output_values = Tensor([1, 3, 4, 5, 6, 7, 2], dtype=v_type)
    expect_forward_output_shape = (2, 9, 4)
    expect_forward_output = (expect_forward_output_indices, expect_forward_output_values, expect_forward_output_shape)
    judge_result_correct(forward_output, expect_forward_output)


    indices0 = Tensor([[0, 0, 1], [1, 0, 2]], dtype=i_type)
    values0 = Tensor([1, 2], dtype=v_type)
    shape0 = (2, 4, 4)
    indices1 = Tensor([[0, 0, 1], [0, 2, 2]], dtype=i_type)
    values1 = Tensor([3, 4], dtype=v_type)
    shape1 = (2, 5, 4)
    indices2 = Tensor([[0, 1, 1], [0, 1, 2], [0, 1, 3]], dtype=i_type)
    values2 = Tensor([5, 6, 7], dtype=v_type)
    shape2 = (2, 3, 4)
    forward_net = SparseConcatNet()
    axis = 1
    #net run
    forward_output = forward_net(axis, (indices0, values0, shape0, \
                                 indices1, values1, shape1, indices2, values2, shape2), 3)
    expect_forward_output_indices = Tensor([[0, 0, 1], [0, 4, 1], [0, 6, 2], [0, 10, 1], [0, 10, 2], [0, 10, 3], [1, 0, 2]], dtype=i_type)
    expect_forward_output_values = Tensor([1, 3, 4, 5, 6, 7, 2], dtype=v_type)
    expect_forward_output_shape = (2, 12, 4)
    expect_forward_output = (expect_forward_output_indices, expect_forward_output_values, expect_forward_output_shape)
    judge_result_correct(forward_output, expect_forward_output)


def error_case_wring_indices(i_type, v_type):
    indices0 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values0 = Tensor([1, 2], dtype=v_type)
    shape0 = (3, 4)
    indices1 = Tensor([[0, 8], [0, 2]], dtype=i_type)
    values1 = Tensor([3, 4], dtype=v_type)
    shape1 = (3, 4)
    indices2 = Tensor([[1, 1], [1, 2], [1, 3]], dtype=i_type)
    values2 = Tensor([5, 6, 7], dtype=v_type)
    shape2 = (3, 4)
    forward_net = SparseConcatNet()
    axis = 1
    #net run
    try:
      forward_output = forward_net(axis, (indices2, values2, shape2, \
                                 indices1, values1, shape1, indices0, values0, shape0), 3)
    except Exception:
      assert(True)
    assert(False)


def error_case_wring_shape(i_type, v_type):
    indices0 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values0 = Tensor([1, 2], dtype=v_type)
    shape0 = (4, 4)
    indices1 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values1 = Tensor([3, 4], dtype=v_type)
    shape1 = (3, 4)
    indices2 = Tensor([[1, 1], [1, 2], [1, 3]], dtype=i_type)
    values2 = Tensor([5, 6, 7], dtype=v_type)
    shape2 = (3, 4)
    forward_net = SparseConcatNet()
    axis = 1
    #net run
    try:
      forward_output = forward_net(axis, (indices2, values2, shape2, \
                                 indices1, values1, shape1, indices0, values0, shape0), 3)
    except Exception:
      assert(True)
    assert(False)


def error_case_wring_axis(i_type, v_type):
    indices0 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values0 = Tensor([1, 2], dtype=v_type)
    shape0 = (3, 4)
    indices1 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values1 = Tensor([3, 4], dtype=v_type)
    shape1 = (3, 4)
    indices2 = Tensor([[1, 1], [1, 2], [1, 3]], dtype=i_type)
    values2 = Tensor([5, 6, 7], dtype=v_type)
    shape2 = (3, 4)
    forward_net = SparseConcatNet()
    axis = 2
    #net run
    try:
      forward_output = forward_net(axis, (indices2, values2, shape2, \
                                 indices1, values1, shape1, indices0, values0, shape0), 3)
    except Exception:
      assert(True)
    assert(False)


def error_case_wring_type():
    indices0 = Tensor([[0, 1], [0, 2]], dtype=mstype.int32)
    values0 = Tensor([1, 2], dtype=mstype.int32)
    shape0 = (3, 4)
    indices1 = Tensor([[0, 1], [0, 2]], dtype=mstype.int32)
    values1 = Tensor([3, 4], dtype=mstype.int32)
    shape1 = (3, 4)
    indices2 = Tensor([[1, 1], [1, 2], [1, 3]], dtype=mstype.int32)
    values2 = Tensor([5.0, 6.0, 7.0], dtype=mstype.float32)
    shape2 = (3, 4)
    forward_net = SparseConcatNet()
    axis = 2
    #net run
    try:
      forward_output = forward_net(axis, (indices2, values2, shape2, \
                                 indices1, values1, shape1, indices0, values0, shape0), 3)
    except Exception:
      assert(True)
    assert(False)


def sparse_concat_float(i_type, v_type):
    indices0 = Tensor([[0, 1], [1, 2]], dtype=i_type)
    values0 = Tensor([1.0, 2.0], dtype=v_type)
    shape0 = (3, 4)
    input0 = COOTensor(indices0, values0, shape0)
    indices1 = Tensor([[0, 0], [1, 1]], dtype=i_type)
    values1 = Tensor([3.0, 4.0], dtype=v_type)
    shape1 = (3, 4)
    input1 = COOTensor(indices1, values1, shape1)
    forward_net = SparseConcatNet()
    axis = 1
    #net run
    forward_output = forward_net(axis, (indices0, values0, shape0, indices1, values1, shape1), 2)
    expect_forward_output_indices = Tensor([[0, 1], [0, 4], [1, 2], [1, 5]], dtype=i_type)
    expect_forward_output_values = Tensor([1.0, 3.0, 2.0, 4.0], dtype=v_type)
    expect_forward_output_shape = (3, 8)
    expect_forward_output = (expect_forward_output_indices, expect_forward_output_values, expect_forward_output_shape)
    judge_result_correct(forward_output, expect_forward_output)
    #single op run
    forward_output = F.sparse_concat(axis, (input0, input1))
    judge_result_correct(forward_output, expect_forward_output)


    indices0 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values0 = Tensor([1.0, 2.0], dtype=v_type)
    shape0 = (3, 4)
    indices1 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values1 = Tensor([3.0, 4.0], dtype=v_type)
    shape1 = (3, 4)
    forward_net = SparseConcatNet()
    axis = 1
    #net run
    forward_output = forward_net(axis, (indices0, values0, shape0, indices1, values1, shape1), 2)
    expect_forward_output_indices = Tensor([[0, 1], [0, 2], [0, 5], [0, 6]], dtype=i_type)
    expect_forward_output_values = Tensor([1.0, 2.0, 3.0, 4.0], dtype=v_type)
    expect_forward_output_shape = (3, 8)
    expect_forward_output = (expect_forward_output_indices, expect_forward_output_values, expect_forward_output_shape)
    judge_result_correct(forward_output, expect_forward_output)


    indices0 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values0 = Tensor([1.0, 2.0], dtype=v_type)
    shape0 = (3, 4)
    indices1 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values1 = Tensor([3.0, 4.0], dtype=v_type)
    shape1 = (3, 4)
    indices2 = Tensor([[1, 1], [1, 2], [1, 3]], dtype=i_type)
    values2 = Tensor([5.0, 6.0, 7.0], dtype=v_type)
    shape2 = (3, 4)
    forward_net = SparseConcatNet()
    axis = 1
    #net run
    forward_output = forward_net(axis, (indices0, values0, shape0, \
                                 indices1, values1, shape1, indices2, values2, shape2), 3)
    expect_forward_output_indices = Tensor([[0, 1], [0, 2], [0, 5], [0, 6], [1, 9], [1, 10], [1, 11]], dtype=i_type)
    expect_forward_output_values = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=v_type)
    expect_forward_output_shape = (3, 12)
    expect_forward_output = (expect_forward_output_indices, expect_forward_output_values, expect_forward_output_shape)
    judge_result_correct(forward_output, expect_forward_output)


    indices0 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values0 = Tensor([1.0, 2.0], dtype=v_type)
    shape0 = (3, 4)
    indices1 = Tensor([[0, 1], [0, 2]], dtype=i_type)
    values1 = Tensor([3.0, 4.0], dtype=v_type)
    shape1 = (3, 4)
    indices2 = Tensor([[1, 1], [1, 2], [1, 3]], dtype=i_type)
    values2 = Tensor([5.0, 6.0, 7.0], dtype=v_type)
    shape2 = (3, 4)
    forward_net = SparseConcatNet()
    axis = 1
    #net run
    forward_output = forward_net(axis, (indices2, values2, shape2, \
                                        indices1, values1, shape1, indices0, values0, shape0), 3)
    expect_forward_output_indices = Tensor([[0, 5], [0, 6], [0, 9], [0, 10], [1, 1], [1, 2], [1, 3]], dtype=i_type)
    expect_forward_output_values = Tensor([3.0, 4.0, 1.0, 2.0, 5.0, 6.0, 7.0], dtype=v_type)
    expect_forward_output_shape = (3, 12)
    expect_forward_output = (expect_forward_output_indices, expect_forward_output_values, expect_forward_output_shape)
    judge_result_correct(forward_output, expect_forward_output)


    indices0 = Tensor([[0, 0, 1], [1, 0, 2]], dtype=i_type)
    values0 = Tensor([1, 2], dtype=v_type)
    shape0 = (2, 3, 4)
    indices1 = Tensor([[0, 0, 1], [0, 2, 2]], dtype=i_type)
    values1 = Tensor([3, 4], dtype=v_type)
    shape1 = (2, 3, 4)
    indices2 = Tensor([[0, 1, 1], [0, 1, 2], [0, 1, 3]], dtype=i_type)
    values2 = Tensor([5, 6, 7], dtype=v_type)
    shape2 = (2, 3, 4)
    forward_net = SparseConcatNet()
    axis = 1
    #net run
    forward_output = forward_net(axis, (indices0, values0, shape0, \
                                 indices1, values1, shape1, indices2, values2, shape2), 3)
    expect_forward_output_indices = Tensor([[0, 0, 1], [0, 3, 1], [0, 5, 2], [0, 7, 1], [0, 7, 2], [0, 7, 3], [1, 0, 2]], dtype=i_type)
    expect_forward_output_values = Tensor([1, 3, 4, 5, 6, 7, 2], dtype=v_type)
    expect_forward_output_shape = (2, 9, 4)
    expect_forward_output = (expect_forward_output_indices, expect_forward_output_values, expect_forward_output_shape)
    judge_result_correct(forward_output, expect_forward_output)


    indices0 = Tensor([[0, 0, 1], [1, 0, 2]], dtype=i_type)
    values0 = Tensor([1, 2], dtype=v_type)
    shape0 = (2, 4, 4)
    indices1 = Tensor([[0, 0, 1], [0, 2, 2]], dtype=i_type)
    values1 = Tensor([3, 4], dtype=v_type)
    shape1 = (2, 5, 4)
    indices2 = Tensor([[0, 1, 1], [0, 1, 2], [0, 1, 3]], dtype=i_type)
    values2 = Tensor([5, 6, 7], dtype=v_type)
    shape2 = (2, 3, 4)
    forward_net = SparseConcatNet()
    axis = 1
    #net run
    forward_output = forward_net(axis, (indices0, values0, shape0, \
                                 indices1, values1, shape1, indices2, values2, shape2), 3)
    expect_forward_output_indices = Tensor([[0, 0, 1], [0, 4, 1], [0, 6, 2], [0, 10, 1], [0, 10, 2], [0, 10, 3], [1, 0, 2]], dtype=i_type)
    expect_forward_output_values = Tensor([1, 3, 4, 5, 6, 7, 2], dtype=v_type)
    expect_forward_output_shape = (2, 12, 4)
    expect_forward_output = (expect_forward_output_indices, expect_forward_output_values, expect_forward_output_shape)
    judge_result_correct(forward_output, expect_forward_output)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_sparse_concat_int():
    """
    Feature: Test sparse_concat Ops. And the input COOTensor dtype is int
    Description: Test spare_concat, test different inputs.
    Expectation: Success.
    """
    values_types = (mstype.int8, mstype.int16, mstype.int32, mstype.int64, \
                     mstype.uint8, mstype.uint16, mstype.uint32, mstype.uint64)
    for v_type in values_types:
        sparse_concat_int(mstype.int32, v_type)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_sparse_concat_float():
    """
    Feature: Test sparse_concat Ops. And the input COOTensor dtype is float
    Description: Test spare_concat, test different inputs.
    Expectation: Success.
    """
    sparse_concat_float(mstype.int32, mstype.float32)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_sparse_concat_error_case()
    """
    Feature: Test sparse_concat Ops. And the input COOTensor is error
    Description: Test spare_concat, test different error inputs case.
    Expectation: Cause exception.
    """
    error_case_wring_indices(mstype.int32, mstype.int32)
    error_case_wring_shape(mstype.int32, mstype.int32)
    error_case_wring_axis(mstype.int32, mstype.int32)
    error_case_wring_type()
