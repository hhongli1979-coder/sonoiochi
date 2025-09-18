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
""" test_saved_tensor """
import pytest
import numpy as np

from tests.mark_utils import arg_mark
import mindspore as ms
from mindspore import ops, Tensor, _Function, nn
from mindspore.ops import CustomOpBuilder


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_autograd_saved_tensor_version_check():
    """
    Features: Saved Tensor Version check.
    Description: Test inplace modification on saved tensor triggers version check error.
    Expectation: Raise RuntimeError with version mismatch message.
    """
    x = Tensor([2.0, 3.0])
    y = Tensor(2.0)

    def mul_fn(x, y):
        z = y * 2.0
        out = x * z
        z += 1.0
        return out

    grad_op = ops.GradOperation(get_all=True)(mul_fn)
    with pytest.raises(RuntimeError, match="modified by an inplace operation.*input"):
        grad_op(x, y)

    def inplace_mul_fn(x):
        z = x + 1.0
        z *= z
        return z

    grad_op = ops.GradOperation(get_all=True)(inplace_mul_fn)
    with pytest.raises(RuntimeError, match="modified by an inplace operation.*input"):
        grad_op(y)

    def relu_fn(x):
        out = ops.relu(x)
        out += x
        return out

    grad_op = ops.GradOperation(get_all=True)(relu_fn)
    with pytest.raises(RuntimeError, match="modified by an inplace operation.*output"):
        grad_op(x)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_autograd_custom_function_saved_tensor_version_check():
    """
    Features: Saved Tensor Version check.
    Description: Test inplace modification on the tensor which saved in custom function triggers version check error.
    Expectation: Raise RuntimeError with version mismatch message.
    """
    x = Tensor([1.0, 3.0])
    y = Tensor(2.0)

    class CustomOp(_Function):
        @staticmethod
        def forward(ctx, x, y):
            out1 = x + y
            out2 = x * y
            ctx.save_for_backward(out1, out2)
            return out1, out2

        @staticmethod
        def backward(ctx, grad_out1, grad_out2):
            out1, out2 = ctx.saved_tensors
            return out2 * grad_out1, out1 * grad_out2

    def custom_fn(x, y):
        z1, z2 = CustomOp.apply(x, y)
        z1 *= 2.0
        return z1 + z2

    grad_op = ops.GradOperation(get_all=True)(custom_fn)
    with pytest.raises(RuntimeError, match="modified by an inplace operation.*custom"):
        grad_op(x, y)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_autograd_custom_cpp_function_saved_tensor_version_check():
    """
    Features: Saved Tensor Version check.
    Description: Test inplace modification on the tensor which saved in
                 custom cpp function triggers version check error.
    Expectation: Raise RuntimeError with version mismatch message.
    """

    class CustomMul(nn.Cell):
        def __init__(self):
            super().__init__()
            self.my_ops = CustomOpBuilder("my_function_ops", ['./custom_src/function_ops.cpp'], backend="Ascend").load()

        def construct(self, x, y):
            return self.my_ops.mul(x, y)

    custom_mul = CustomMul()

    def custom_fn(x, y, is_inplace=False):
        z = x + 1.0
        out = custom_mul(z, y)
        if is_inplace:
            z += 1.0
        return out

    x = Tensor([1.0, 3.0])
    y = Tensor([2.0, 3.0])
    ms.grad(custom_fn, grad_position=(0, 1))(x, y, False)
    with pytest.raises(RuntimeError, match="modified by an inplace operation.*custom"):
        ms.grad(custom_fn, grad_position=(0, 1))(x, y, True)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_autograd_saved_tensor_inplace_detach():
    """
    Features: Saved Tensor.
    Description: Test inplace detach on saved tensors.
    Expectation: Leaf inplace detach succeeds, while intermediate inplace detach raises RuntimeError.
    """

    # leaf node
    def leaf_fn(x, y):
        z = x * y
        ops.stop_gradient_(x)
        return z

    def inter_fn(x, y):
        x_relu = ms.mint.functional.relu(x)
        out = x_relu * y
        ops.stop_gradient_(x_relu)
        return out

    x = ms.mint.rand(5)
    y = ms.mint.rand(5)

    # leaf node inplace detach not raise error
    grad_x, grad_y = ms.grad(leaf_fn, grad_position=(0, 1))(x, y)
    np.allclose(grad_y.asnumpy(), x.asnumpy(), 0.00001, 0.00001)

    with pytest.raises(RuntimeError, match="Trying to use a saved tensor that has been detached in-place"):
        ms.grad(inter_fn, grad_position=(0, 1))(x, y)


def pack_to_cpu(x):
    return x.to('CPU')


def unpack_to_ascend(x):
    return x.to('Ascend')


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_saved_tensor_hook_offload():
    """
    Features: Saved Tensor Hook.
    Description: Test saved tensor hook with offloading.
    Expectation: Gradients with and without offloading should match and memory usage should be lower with offloading.
    """
    input_x = Tensor(np.random.rand(1000, 1000), dtype=ms.float32)
    memory_record = []

    def fn(x, is_offload):
        y = x * x

        def scope(y, is_offload):
            if is_offload:
                with ms.saved_tensors_hooks(pack_to_cpu, unpack_to_ascend):
                    z = ms.mint.functional.relu(y)
            else:
                z = ms.mint.functional.relu(y)
            return z + 1.0

        out = scope(y, is_offload=is_offload)
        ms.runtime.synchronize()
        memory_record.append(ms.runtime.memory_allocated())
        return out

    grad = ms.grad(fn, grad_position=0)(input_x, False).asnumpy()
    grad_offload = ms.grad(fn, grad_position=0)(input_x, True).asnumpy()

    assert np.allclose(grad, grad_offload, 0.00001, 0.00001)
    assert len(memory_record) == 2
    device_memory_gap = memory_record[0] - memory_record[1]
    assert device_memory_gap >= 10 ** 6


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_saved_tensor_custom_function_hook_offload():
    """
    Features: Saved Tensor Hook.
    Description: Test saved tensor hook with offloading in custom function.
    Expectation: Gradients with and without offloading should match and memory usage should be lower with offloading.
    """

    class CustomOp(_Function):
        @staticmethod
        def forward(ctx, x):
            x_mul = x * x
            ctx.save_for_backward(x_mul)
            return x_mul

        @staticmethod
        def backward(ctx, grad):
            x_mul = ctx.saved_tensors[0]
            return grad * x_mul

    input_x = Tensor(np.random.rand(1000, 1000), dtype=ms.float32)
    memory_record = []

    def fn(x, is_offload):
        def scope(x):
            if is_offload:
                with ms.saved_tensors_hooks(pack_to_cpu, unpack_to_ascend):
                    out = CustomOp.apply(x)
            else:
                out = CustomOp.apply(x)
            return out + 2.0

        res = scope(x)
        ms.runtime.synchronize()
        memory_record.append(ms.runtime.memory_allocated())
        return res

    grad = ms.grad(fn, grad_position=0)(input_x, False).asnumpy()
    grad_offload = ms.grad(fn, grad_position=0)(input_x, True).asnumpy()

    assert np.allclose(grad, grad_offload, 0.00001, 0.00001)
    assert len(memory_record) == 2
    device_memory_gap = memory_record[0] - memory_record[1]
    assert device_memory_gap >= 10 ** 6


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_saved_tensors_hooks_nested_apply_innermost():
    """
    Features: Saved Tensor Hook.
    Description: Test nested saved tensors hooks to confirm innermost hook is applied.
    Expectation: Inner hook takes priority, gradients match expected values.
    """

    def fn(input_x, input_y):
        with ms.saved_tensors_hooks(lambda x: x * 2, lambda x: x):
            x_mul = input_x * input_x
            with ms.saved_tensors_hooks(
                    lambda x: x * 3, lambda x: x
            ):
                y_mul = input_y * input_y
        return x_mul + y_mul

    input_x = ms.mint.rand(3, 3, dtype=ms.float32)
    input_y = ms.mint.rand(3, 3, dtype=ms.float32)

    grad_x, grad_y = ms.grad(fn, grad_position=(0, 1))(input_x, input_y)
    expect_grad_x = input_x * 4
    expect_grad_y = input_y * 6
    assert np.allclose(grad_x.asnumpy(), expect_grad_x.asnumpy(), 0.00001, 0.00001)
    assert np.allclose(grad_y.asnumpy(), expect_grad_y.asnumpy(), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_saved_tensors_hooks_ignore_wrapped_number():
    """
    Features: Saved Tensor Hook.
    Description: Test that wrapped numbers (e.g., scalar constants) do not trigger saved_tensors_hooks.
    Expectation: Saved tensor hooks are not called for wrapped numbers.
    """

    def err_hook(x):
        raise RuntimeError("this hook should not be called")

    def fn(x):
        with ms.saved_tensors_hooks(err_hook, err_hook):
            out = ms.ops.auto_generate.mul(x, 3)
        return out

    input_x = ms.mint.rand(5)
    ms.grad(fn, grad_position=0)(input_x)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_disable_saved_tensor_hook():
    """
    Features: Disable Saved Tensor Hook.
    Description: Verify that disable_saved_tensors_hooks works correctly in saved tensor hook context.
    Expectation: The correct error message is raised when hooks are disabled, and gradients match the expected values.
    """
    with ms.disable_saved_tensors_hooks("error message"):
        with pytest.raises(RuntimeError, match="error message"):
            with ms.saved_tensors_hooks(lambda x: x, lambda x: x):
                pass

    with ms.saved_tensors_hooks(lambda x: x, lambda x: x):
        with pytest.raises(RuntimeError, match="error message"):
            with ms.disable_saved_tensors_hooks("error message"):
                pass

    def fn(input_x):
        with ms.saved_tensors_hooks(lambda x: x + 1.0, lambda x: x + 1.0):
            y = input_x * input_x
            with ms.disable_saved_tensors_hooks("error message", is_error_on_outer_hook=False):
                out = y * y
        return out

    input_tensor = ms.mint.rand(5)
    grad = ms.grad(fn, grad_position=0)(input_tensor)
    expect_grad = 2 * (input_tensor * input_tensor) * (input_tensor + 2.0) * 2
    assert np.allclose(grad.asnumpy(), expect_grad.asnumpy(), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_disable_saved_tensor_hook_nested():
    """
    Features: Disable Saved Tensor Hook.
    Description: Verify that nested disable_saved_tensors_hooks prioritizes the inner error message.
    Expectation: The inner error message is raised.
    """
    with ms.disable_saved_tensors_hooks("outer"):
        with ms.disable_saved_tensors_hooks("inner"):
            with pytest.raises(RuntimeError, match="inner"):
                with ms.saved_tensors_hooks(
                        lambda x: x + 1.0, lambda x: x * 2.0
                ):
                    pass
