# Copyright 2025 Huawei Technologies Co., Ltd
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
""" test_custom_cpp_function """

import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, Parameter, ops, nn
import mindspore._c_expression as cpp_ops
from tests.mark_utils import arg_mark


class MultiInputNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.p = Parameter(2.0, requires_grad=True)

    def construct(self, x, y):
        z = cpp_ops.test_multi_input_op(x, y)
        return cpp_ops.test_multi_input_op(z, self.p)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_custom_cpp_function_multi_input():
    """
    Feature: Custom cpp autograd function.
    Description: Custom forward function of multi input single output.
    Expectation: success.
    """
    x = Tensor(1.0, ms.float32) * 2
    y = Tensor(1.0, ms.float32) * 3
    net = MultiInputNet()
    grad_op = ms.value_and_grad(net, grad_position=(0, 1), weights=net.trainable_params())
    out, grads = grad_op(x, y)
    assert np.allclose(out.asnumpy(), np.array([12.0], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(grads[0][0].asnumpy(), np.array([6.0], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(grads[0][1].asnumpy(), np.array([4.0], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(grads[1][0].asnumpy(), np.array([6.0], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_custom_cpp_function_multi_input_error():
    """
    Feature: Custom cpp autograd function.
    Description: The size of backward return is not eq to the size of forward inputs.
    Expectation: Raise RuntimeError.
    """
    x = Tensor(1.0, ms.float32)
    y = Tensor(1.0, ms.float32)

    def fn(x, y):
        return cpp_ops.test_multi_input_error_op(x, y)

    grad_ops = ops.GradOperation(get_all=True)
    with pytest.raises(RuntimeError) as err:
        grad_ops(fn)(x, y)
    assert "returned an incorrect number of gradients" in str(err.value)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_custom_cpp_function_multi_input_multi_output():
    """
    Feature: Custom cpp autograd function.
    Description: Custom cpp function of multi input multi output.
    Expectation: success.
    """

    def fn(x, y):
        return cpp_ops.test_multi_input_multi_output_op(x, y)

    x = Tensor(1.0, ms.float32)
    y = Tensor(2.0, ms.float32)

    grad_op = ms.value_and_grad(fn, grad_position=(0, 1))
    out, grads = grad_op(x, y)
    assert np.allclose(out[0].asnumpy(), np.array([2.0], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(out[1].asnumpy(), np.array([3.0], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(grads[0].asnumpy(), np.array([3.0], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(grads[1].asnumpy(), np.array([2.0], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_custom_cpp_function_multi_input_has_no_tensor():
    """
    Feature: Custom cpp autograd function.
    Description: Input has no Tensor.
    Expectation: success.
    """

    def fn(x, flag, y):
        return cpp_ops.test_input_has_not_tensor_op(x, flag, y)

    x = Tensor(3.0, ms.float32)
    y = Tensor(4.0, ms.float32)

    grad_op = ops.GradOperation(get_all=True)
    grads = grad_op(fn)(x, True, y)
    assert np.allclose(grads[0].asnumpy(), np.array([1.0], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(grads[1].asnumpy(), np.array([2.0], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_custom_cpp_function_multi_input_has_no_tensor_error():
    """
    Feature: Custom cpp autograd function.
    Description: Input is not a Tensor, but grad return not nullptr.
    Expectation: Raise RuntimeError.
    """

    def fn(x, flag, y):
        return cpp_ops.test_input_has_not_tensor_error_op(x, flag, y)

    x = Tensor(3.0, ms.float32)
    y = Tensor(4.0, ms.float32)

    grad_op = ops.GradOperation(get_all=True)

    with pytest.raises(RuntimeError) as err:
        grad_op(fn)(x, False, y)
    assert "the corresponding forward input was not a Tensor" in str(err.value)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_custom_cpp_function_needs_input_grad():
    """
    Feature: Custom cpp autograd function.
    Description: Verify whether the NeedsInputGrad function correctly.
    Expectation: Not raise error.
    """

    def fn(x, y):
        return cpp_ops.test_needs_input_grad_op(x, y)

    x = Tensor(1.0, ms.float32)
    y = Tensor(2.0, ms.float32)

    grad_op = ops.GradOperation()
    grad_op(fn)(x, y)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_custom_cpp_function_need_grad():
    """
    Feature: Custom cpp autograd function.
    Description: Verify whether the NeedGrad function correctly.
    Expectation: Not raise error.
    """

    def fn(x, y):
        _ = cpp_ops.test_need_grad_op(x, y)
        return x * y

    x = Tensor(1.0, ms.float32)
    y = Tensor(2.0, ms.float32)

    grad_op = ops.GradOperation()
    grad_op(fn)(x, y)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_custom_cpp_function_needs_input_grad_out_of_range():
    """
    Feature: Custom cpp autograd function.
    Description: Use the NeedsInputGrad function out of range.
    Expectation: Raise Runtime Error.
    """

    def fn(x):
        return cpp_ops.test_needs_input_grad_error_op(x)

    x = Tensor(1.0, ms.float32)
    grad_op = ops.GradOperation(get_all=True)
    with pytest.raises(RuntimeError) as err:
        grad_op(fn)(x)
    assert "output edge index out of range" in str(err.value)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_custom_cpp_function_materialize_grads():
    """
    Feature: Custom cpp autograd function.
    Description: Test Materialize Grads.
    Expectation: Not raise error.
    """

    def fn(x, is_material_grads):
        z, _ = cpp_ops.test_materialize_grads_op(x, is_material_grads)
        return z

    x = Tensor(2.0, ms.float32)

    grad_op = ops.GradOperation(get_all=True)
    grad_op(fn)(x, True)
    grad_op(fn)(x, False)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_custom_cpp_function_dirty_tensor_must_be_output():
    """
    Feature: Custom cpp autograd function.
    Description: Custom Cpp Function dirty input is not return as output.
    Expectation: Raise RuntimeError.
    """
    x = Tensor(2.0, ms.float32)
    y = Tensor(3.0, ms.float32)

    def fn(x, y):
        z = x * y
        return cpp_ops.test_dirty_input_not_return_error_op(z, x)

    grad_op = ops.GradOperation(get_all=True)
    with pytest.raises(RuntimeError) as err:
        grad_op(fn)(x, y)
    assert "The dirty tensors must all be outputs of the forward function." in str(err.value)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_custom_cpp_function_dirty_view_multi_output_error():
    """
    Feature: Custom cpp autograd function.
    Description: The dirty tensor is view and function is multi-output is prohibited.
    Expectation: Raise RuntimeError.
    """
    x = Tensor([2, 2], ms.float32)
    y = Tensor([3, 3], ms.float32)

    def fn(x, y):
        x1, y1 = x[0], y[1]
        return cpp_ops.test_dirty_multi_output_op(x1, y1)

    grad_op = ops.GradOperation(get_all=True)
    with pytest.raises(RuntimeError) as err:
        grad_op(fn)(x, y)
    assert "A view is one of output for multi output operator" in str(err.value)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_custom_cpp_function_dirty_tensor_is_need_grad_leaf():
    """
    Feature: Custom cpp autograd function.
    Description: The leaf tensor which needs grad is modified.
    Expectation: Raise RuntimeError.
    """
    x = Tensor([2, 2], ms.float32)
    y = Tensor([3, 3], ms.float32)

    def fn(x, y):
        return cpp_ops.test_inplace_mul_op(x, y)

    grad_op = ops.GradOperation(get_all=True)
    with pytest.raises(RuntimeError) as err:
        grad_op(fn)(x, y)
    assert "A leaf tensor that need grad is being used in an inplace operator" in str(err.value)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_custom_cpp_function_mark_no_diff():
    """
    Feature: Custom cpp autograd function.
    Description: The output of function is marked non-diff.
    Expectation: success.
    """
    x = Tensor([2, 2], ms.float32)
    y = Tensor([3, 3], ms.float32)

    def fn(x, y):
        z = x * y
        return cpp_ops.test_mark_no_diff_op(z, y)

    grad_op = ops.GradOperation(get_all=True)
    grad = grad_op(fn)(x, y)
    assert np.allclose(grad[0].asnumpy(), np.array([0.0, 0.0], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(grad[1].asnumpy(), np.array([0.0, 0.0], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_custom_cpp_function_mark_input_no_diff():
    """
    Feature: Custom cpp autograd function.
    Description: The output of function is marked non-diff when output is input.
    Expectation: success.
    """
    x = Tensor([2, 2], ms.float32)

    def fn(x):
        x_no_diff, _ = cpp_ops.test_mark_input_no_diff_op(x)
        return x * x_no_diff

    grad_op = ops.GradOperation(get_all=True)
    grad = grad_op(fn)(x)
    assert np.allclose(grad[0].asnumpy(), np.array([2.0, 2.0], dtype=np.float32), 0.00001, 0.00001)
