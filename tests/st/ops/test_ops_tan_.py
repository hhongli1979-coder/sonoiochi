# Copyright 2025 Huawei Technotanhies Co., Ltd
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
import pytest
import numpy as np
import mindspore as ms
from mindspore import context, Tensor, ops
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark
from tests.st.ops.ops_binary_cases import ops_binary_cases, OpsBinaryCase

class Net(ms.nn.Cell):
    def construct(self, x):
        y = x * 1
        return y.tan_()

def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)

def inplace_tan_forward_func(x):
    return Net()(x)

def inplace_tan_backward_func(x):
    grad = ops.GradOperation(get_all=True)
    return grad(Net())(x)

def ops_inplace_tan_check_output(input_binary_data=None, output_binary_data=None):
    output = inplace_tan_forward_func(Tensor(input_binary_data[0]))
    output_np_fixed = np.nan_to_num(output.asnumpy())
    output_binary_data_fixed = np.nan_to_num(output_binary_data[0])
    assert np.allclose(output_np_fixed, output_binary_data_fixed, 1e-04, 1e-04)
    grad_output = inplace_tan_backward_func(Tensor(input_binary_data[0]))
    grad_output_np_fixed = np.nan_to_num(grad_output[0].asnumpy())
    grad_binary_data_fixed = np.nan_to_num(output_binary_data[1])
    assert np.allclose(grad_output_np_fixed, grad_binary_data_fixed, 1e-04, 1e-4)

@ops_binary_cases(OpsBinaryCase(input_info=[((2, 3, 4), np.float16)],
                                output_info=[((2, 3, 4), np.float16), ((2, 3, 4), np.float16)],
                                extra_info='SD5B'))
def ops_inplace_tan_binary_case1(input_binary_data=None, output_binary_data=None):
    ops_inplace_tan_check_output(input_binary_data, output_binary_data)

@ops_binary_cases(OpsBinaryCase(input_info=[((3, 4, 5, 6), np.float32)],
                                output_info=[((3, 4, 5, 6), np.float32), ((3, 4, 5, 6), np.float32)],
                                extra_info='SD5B'))
def ops_inplace_tan_binary_case2(input_binary_data=None, output_binary_data=None):
    ops_inplace_tan_check_output(input_binary_data, output_binary_data)

@ops_binary_cases(OpsBinaryCase(input_info=[((7, 9, 3, 6, 4), np.float64)],
                                output_info=[((7, 9, 3, 6, 4), np.float64), ((7, 9, 3, 6, 4), np.float64)],
                                extra_info='SD5B'))
def ops_inplace_tan_binary_case3(input_binary_data=None, output_binary_data=None):
    ops_inplace_tan_check_output(input_binary_data, output_binary_data)

@arg_mark(plat_marks=['platform_ascend910b'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_inplace_tan(mode):
    """
    Feature: tensor.tan_()
    Description: Verify the result of tensor.tan_
    Expectation: success
    """
    context.set_context(mode=mode)
    ops_inplace_tan_binary_case1()
    ops_inplace_tan_binary_case2()
    ops_inplace_tan_binary_case3()


@arg_mark(plat_marks=['platform_ascend910b'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='essential')
def test_inplace_tan_dynamic_shape():
    """
    Feature: pyboost function.
    Description: test function tan_ forward with dynamic shape.
    Expectation: expect correct result.
    """
    input1 = ms.Tensor(generate_random_input((7, 8, 9), np.float32))

    input2 = ms.Tensor(generate_random_input((7, 8, 9, 4), np.float32))

    TEST_OP(inplace_tan_forward_func, [[input1], [input2]], "inplace_tan",
            disable_mode=['GRAPH_MODE', 'GRAPH_MODE_O0'], inplace_update=True)
