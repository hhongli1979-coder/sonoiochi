import numpy as np
import pytest
from tests.mark_utils import arg_mark
import mindspore.common.dtype as mstype
import mindspore.nn as nn
import mindspore as ms
from mindspore import Tensor
from mindspore import context
from mindspore import ops
from tests.st.ops.ops_binary_cases import ops_binary_cases, OpsBinaryCase

class Net1(nn.Cell):
    def construct(self, input, other):
        input = input * 1
        other = other * 1
        input.div_(other)
        return input

class Net2(nn.Cell):
    def construct(self, input, other, rounding_mode):
        input = input * 1
        other = other * 1
        input.div_(other, rounding_mode=rounding_mode)
        return input

def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)

def inplace_div_backward_func(input, other):
    grad = ops.GradOperation(get_all=True)
    return grad(Net1())(input, other)

def inplace_div_rounding_mode_backward_func(input, other, rounding_mode):
    grad = ops.GradOperation(get_all=True)
    return grad(Net2())(input, other, rounding_mode=rounding_mode)

@ops_binary_cases(OpsBinaryCase(input_info=[((6, 64, 88, 160), np.float32), ((6, 64, 88, 160), np.float32)],
                                output_info=[((6, 64, 88, 160), np.float32), ((6, 64, 88, 160), np.float32)],
                                extra_info='SD5B'), binary_data_path='/home/opsdev/chencheng/mindspore-tests-benchmark1/mindspore-tests-benchmark')
def ops_div_binary_case1(input_binary_data=None, output_binary_data=None):
    input1 = Tensor(input_binary_data[0])
    input2 = Tensor(input_binary_data[1])
    output = inplace_div_backward_func(input1, input2)
    assert np.allclose(output[0].asnumpy(), output_binary_data[0], 1e-04, 1e-04)
    assert np.allclose(output[1].asnumpy(), output_binary_data[1], 1e-04, 1e-04)

@ops_binary_cases(OpsBinaryCase(input_info=[((6, 64, 88, 160), np.float32)],
                                output_info=[((6, 64, 88, 160), np.float32)],
                                extra_info='SD5B'), binary_data_path='/home/opsdev/chencheng/mindspore-tests-benchmark1/mindspore-tests-benchmark')
def ops_div_binary_case2(input_binary_data=None, output_binary_data=None):
    output = inplace_div_backward_func(Tensor(input_binary_data[0]), 7)
    assert np.allclose(output[0].asnumpy(), output_binary_data, 1e-04, 1e-04)

@ops_binary_cases(OpsBinaryCase(input_info=[((7, 9, 8, 4), np.float32), ((7, 9, 8, 4), np.float32)],
                                output_info=[((7, 9, 8, 4), np.float32), ((7, 9, 8, 4), np.float32)],
                                extra_info='SD5B'), binary_data_path='/home/opsdev/chencheng/mindspore-tests-benchmark1/mindspore-tests-benchmark')
def ops_div_binary_case3(input_binary_data=None, output_binary_data=None):
    input1 = Tensor(input_binary_data[0])
    input2 = Tensor(input_binary_data[1])
    output = inplace_div_rounding_mode_backward_func(input1, input2, 'floor')
    assert np.allclose(output[0].asnumpy(), output_binary_data[0], 1e-04, 1e-04)
    assert np.allclose(output[1].asnumpy(), output_binary_data[1], 1e-04, 1e-04)

@ops_binary_cases(OpsBinaryCase(input_info=[((6, 8, 3, 2), np.float32)],
                                output_info=[((6, 8, 3, 2), np.float32)],
                                extra_info='SD5B'), binary_data_path='/home/opsdev/chencheng/mindspore-tests-benchmark1/mindspore-tests-benchmark')
def ops_div_binary_case4(input_binary_data=None, output_binary_data=None):
    output = inplace_div_rounding_mode_backward_func(Tensor(input_binary_data[0]), 9, 'floor')
    assert np.allclose(output[0].asnumpy(), output_binary_data, 1e-04, 1e-04)

@arg_mark(plat_marks=['platform_ascend910b'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
def test_inplace_div_backward(mode):
    """
    Feature: tensor.divide()
    Description: Verify the result of tensor.divide
    Expectation: success
    """
    context.set_context(mode=mode)
    ops_div_binary_case1()
    ops_div_binary_case2()
    ops_div_binary_case3()
    ops_div_binary_case4()
