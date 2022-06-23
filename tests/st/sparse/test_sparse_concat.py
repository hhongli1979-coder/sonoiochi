import pytest
import numpy as np
from mindspore import Tensor, COOTensor
from mindspore.ops import functional as F
import mindspore.common.dtype as mstype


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
    axis = 1
    expect_forward_output_indices = Tensor([[0, 1], [0, 4], [1, 2], [1, 5]], dtype=i_type)
    expect_forward_output_values = Tensor([1, 3, 2, 4], dtype=v_type)
    expect_forward_output_shape = (3, 8)
    expect_forward_output = (expect_forward_output_indices, expect_forward_output_values, expect_forward_output_shape)
    #single op run
    forward_output = F.sparse_concat(axis, (input0, input1))
    judge_result_correct(forward_output, expect_forward_output)


def sparse_concat_float(i_type, v_type):
    indices0 = Tensor([[0, 1], [1, 2]], dtype=i_type)
    values0 = Tensor([1.0, 2.0], dtype=v_type)
    shape0 = (3, 4)
    input0 = COOTensor(indices0, values0, shape0)
    indices1 = Tensor([[0, 0], [1, 1]], dtype=i_type)
    values1 = Tensor([3.0, 4.0], dtype=v_type)
    shape1 = (3, 4)
    input1 = COOTensor(indices1, values1, shape1)
    axis = 1
    expect_forward_output_indices = Tensor([[0, 1], [0, 4], [1, 2], [1, 5]], dtype=i_type)
    expect_forward_output_values = Tensor([1.0, 3.0, 2.0, 4.0], dtype=v_type)
    expect_forward_output_shape = (3, 8)
    expect_forward_output = (expect_forward_output_indices, expect_forward_output_values, expect_forward_output_shape)
    #single op run
    forward_output = F.sparse_concat(axis, (input0, input1))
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
    values_types = (mstype.int32, mstype.int64, \
                    mstype.uint32, mstype.uint64)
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
