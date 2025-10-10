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
""" test_auto_grad """

import numpy as np
import pytest
import msadapter as torch
from mindspore import jit
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_normal():
    """
    Feature: Test backward normal
    Description: Test backward api
    Expectation: Success.
    """
    x = torch.tensor([3.0], requires_grad=True)
    y = torch.tensor([5.0], requires_grad=True)
    z = x * y
    z.backward()
    assert np.allclose(x.grad.numpy(), np.array([5], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(y.grad.numpy(), np.array([3], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_normal2():
    """
    Feature: Test backward api
    Description: Test backward api requires_grad
    Expectation: Success.
    """
    x = torch.tensor([3.0], requires_grad=True)
    y = torch.tensor([5.0], requires_grad=True)
    z = x * y
    h = z.detach()
    h.requires_grad_(True)
    z = h * h
    z += h
    z.backward()
    assert np.allclose(h.grad.numpy(), np.array([31], dtype=np.float32), 0.00001, 0.00001)
    assert x.grad is None
    assert y.grad is None


@jit
def jit_net(x):
    y = x * x
    z = y + y
    return z


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_with_jit():
    """
    Feature: Test backward api
    Description: Test backward api requires_grad
    Expectation: Success.
    """
    x = torch.tensor([3.0], requires_grad=True)
    y = torch.tensor([5.0], requires_grad=True)
    z = x * y
    h = jit_net(z)
    z = h * h
    z += h
    z.backward()
    assert np.allclose(x.grad.numpy(), np.array([270300], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_accumulate():
    """
    Feature: Test backward api
    Description: Test backward api accumulate
    Expectation: Success.
    """
    x = torch.tensor([3.0], requires_grad=True)
    y = torch.tensor([5.0], requires_grad=True)
    z = x * y
    z.backward()
    h = x + y
    h.backward()
    assert np.allclose(x.grad.numpy(), np.array([6], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(y.grad.numpy(), np.array([4], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_constant_tensor():
    """
    Feature: Test backward api
    Description: Test backward api accumulate
    Expectation: Success.
    """
    x = torch.tensor([3.0], requires_grad=True)
    y = torch.tensor([5.0], requires_grad=True)
    with torch.no_grad():
        z = x * y
    with pytest.raises(RuntimeError) as err:
        z.backward()
    assert "doesn't requires grad and not have a grad_fn" in str(err.value)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_get_grad():
    """
    Feature: Test backward api
    Description: Test backward api accumulate
    Expectation: Success.
    """
    x = torch.tensor([3.0])
    assert x.grad is None
    x.requires_grad_(True)
    assert x.grad is None
    y = torch.tensor([5.0], requires_grad=True)
    z = x * y
    z.backward()
    assert np.allclose(x.grad.numpy(), np.array([5.], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(y.grad.numpy(), np.array([3.], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_set_grad_none():
    """
    Feature: Test backward api
    Description: Test backward api set grad none
    Expectation: Success.
    """
    x = torch.tensor([3.0])
    x.grad = None
    x.requires_grad_(True)
    y = torch.tensor([5.0], requires_grad=True)
    z = x * y
    z.backward()
    x.grad = None
    y.grad = None
    h = x + y
    h.backward()
    assert np.allclose(x.grad.numpy(), np.array([1], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(y.grad.numpy(), np.array([1], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_set_grad_err_shape():
    """
    Feature: Test backward api
    Description: Test backward api set grad none
    Expectation: Success.
    """
    x = torch.tensor([3.0], requires_grad=True)
    y = torch.tensor([5.0], requires_grad=True)
    z = x * y
    z.backward()
    with pytest.raises(RuntimeError) as err:
        x.grad = torch.tensor([3], dtype=torch.int64)
    assert "expected device" in str(err.value) or "dtype" in str(err.value)
    with pytest.raises(RuntimeError) as err:
        y.grad = torch.tensor([3.0, 6.0])
    assert "shape" in str(err.value) or "size" in str(err.value)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_twice_exception():
    """
    Feature: Test backward api
    Description: Test backward api set grad none
    Expectation: Success.
    """
    x = torch.tensor([3.0], requires_grad=True)
    y = torch.tensor([5.0], requires_grad=True)
    z = x * y
    z.backward()
    with pytest.raises(RuntimeError) as err:
        z.backward()
    assert "Try to backward the graph twice" in str(err.value)


class FunctionNet(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        t = x * x
        z = t + t
        ctx.save_for_backward(x)
        return z

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        return grad_output * 3 * x  # 修改为更合理的梯度计算


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_twice_custom_function_exception():
    """
    Feature: Test backward api
    Description: Test backward api set grad none
    Expectation: Success.
    """
    x = torch.tensor([3.0], requires_grad=True)
    y = torch.tensor([5.0], requires_grad=True)
    z = x * y
    z = FunctionNet.apply(z)
    z.backward()
    with pytest.raises(RuntimeError) as err:
        z.backward()
    assert "Try to backward the graph twice" in str(err.value)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_twice():
    """
    Feature: Test backward api
    Description: Test backward api set grad none
    Expectation: Success.
    """
    x = torch.tensor([3.0], requires_grad=True)
    y = torch.tensor([5.0], requires_grad=True)
    z = x * y
    z.backward(retain_graph=True)
    z.backward()
    assert np.allclose(x.grad.numpy(), np.array([10], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(y.grad.numpy(), np.array([6], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_high_order():
    """
    Feature: Test backward api
    Description: Test backward api high order
    Expectation: Success.
    """
    x = torch.tensor([3.0], requires_grad=True)
    z = x * x
    z.backward(create_graph=True)
    x.grad.backward()
    assert np.allclose(x.grad.numpy(), np.array([8.], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_register_hook():
    """
    Feature: Test backward api
    Description: Test backward api register hook
    Expectation: Success.
    """
    x = torch.tensor([3.0], requires_grad=True)
    x.register_hook(lambda grad: grad * 2)
    z = x * x
    z.backward()
    assert np.allclose(x.grad.numpy(), np.array([12.], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_set_requires_grad_register_hook():
    """
    Feature: Test backward api
    Description: Test backward api set requires grad false and register hook
    Expectation: Success.
    """
    x = torch.tensor([3.0], requires_grad=True)
    x.register_hook(lambda grad: grad * 2)
    x.requires_grad_(False)
    x.requires_grad_(True)
    z = x * x
    z.backward()
    assert np.allclose(x.grad.numpy(), np.array([12.], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_is_leaf():
    """
    Feature: Test backward api
    Description: Test backward api is leaf
    Expectation: Success.
    """
    x = torch.tensor([3.0])
    assert x.is_leaf is True
    x.requires_grad_(True)
    z = x * x
    assert z.is_leaf is False


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_retain_grad():
    """
    Feature: Test backward api
    Description: Test backward api retain_grad
    Expectation: Success.
    """
    x = torch.tensor([2.0, 1.0], requires_grad=True)
    assert not hasattr(x, 'retains_grad') or not x.retains_grad
    y = x * x
    y.retain_grad()
    y.sum().backward(retain_graph=True)
    assert y.retains_grad
    assert np.allclose(y.grad.numpy(), np.array([1.0, 1.0], dtype=np.float32), 0.00001, 0.00001)

    z = y * y
    z.sum().backward()
    assert np.allclose(y.grad.numpy(), np.array([9.0, 3.0], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_retain_grad_inplace():
    """
    Feature: Test backward api
    Description: Test backward api retain_grad inplace
    Expectation: Success.
    """
    x = torch.tensor([2.0, 1.0], requires_grad=True)
    y = x + 1.0
    y.retain_grad()
    assert y.retains_grad
    y.mul_(2.0)
    assert y.retains_grad
    z = y * y
    z.sum().backward()
    assert np.allclose(y.grad.numpy(), np.array([12.0, 8.0], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_retain_grad_view_inplace():
    """
    Feature: Test backward api
    Description: Test backward api retain_grad view inplace
    Expectation: Success.
    """
    x = torch.tensor([2.0, 3.0], requires_grad=True)
    y = x + x
    y.retain_grad()
    assert y.retains_grad

    y_view = y[1]
    y_view.retain_grad()
    assert y_view.retains_grad

    y[0].mul_(2.0)
    assert y.retains_grad
    z = y * y_view
    z.sum().backward()
    assert np.allclose(y.grad.numpy(), np.array([6.0, 20.0], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(y_view.grad.numpy(), np.array([14.0], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_version():
    """
    Feature: Test backward api
    Description: Test backward api version
    Expectation: Success.
    """
    x = torch.tensor([2.0, 1.0])
    assert not hasattr(x, '_version') or not x._version
    x_view = x[0]
    x.add_(2.0)
    assert hasattr(x, '_version') and x._version == 1
    assert hasattr(x_view, '_version') and x_view._version == 1
    x_view.add_(1.0)
    assert hasattr(x, '_version') and x._version == 2


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_output_nr():
    """
    Feature: Test backward api
    Description: Test backward api output_nr
    Expectation: Success.
    """
    x = torch.tensor([2.0, 1.0])
    assert not x.output_nr
    output = torch.split(x, 1, 0)
    assert not output[1].output_nr

    x.requires_grad_(True)
    output = torch.split(x, 1, 0)
    assert output[1].output_nr == 1


class ReturnSelfOps(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        ctx.save_for_backward(*args)
        return args

    @staticmethod
    def backward(ctx, *grads):
        return grads


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_grad_fn():
    """
    Feature: Test backward api
    Description: Test backward api grad_fn
    Expectation: Success.
    """
    x = torch.tensor([2.0, 1.0])
    y = torch.tensor([1.0, 3.0])
    assert x.grad_fn is None

    x.requires_grad_(True)
    y.requires_grad_(True)
    assert x.grad_fn is None  # 在PyTorch中，叶子节点的grad_fn为None
    assert y.grad_fn is None

    x1, y1 = ReturnSelfOps.apply(x, y)
    assert x1.grad_fn is not None
    assert x1.grad_fn.name() == "ReturnSelfOps"

    z = y1 * y
    assert z.grad_fn is not None

    # PyTorch中的next_functions访问方式不同
    next_functions = z.grad_fn.next_functions
    assert next_functions[0][0] is not None
    assert next_functions[1][0] is not None


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_grad_fn_view_inplace():
    """
    Feature: Test backward api
    Description: Test backward api grad_fn, when view + inplace
    Expectation: Success.
    """
    x = torch.tensor([2.0, 1.0])
    y = torch.tensor([1.0, 3.0])
    y.requires_grad_(True)
    x[0] = y[1]
    assert x.grad_fn is not None
    assert x.grad_fn.name() == "CopySlice"

    x = torch.tensor([2.0, 1.0])
    y = torch.tensor([1.0, 3.0])
    y.requires_grad_(True)
    x_view = x[1]
    x[0] = y[1]
    assert x_view.grad_fn is not None
    assert x_view.grad_fn.name() == "AsStrided"


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_grad_fn_register_pre_hook():
    """
    Feature: Test backward api
    Description: Test backward api grad_fn register_pre_hook
    Expectation: Success.
    """
    counter = [0]

    def pre_hook1(grads):
        counter[0] += 1

    def pre_hook2(grads):
        counter[0] += 1
        return tuple([grad * 2 for grad in grads])

    def pre_hook3(grads):
        counter[0] += 1
        return tuple([grad + 1.0 for grad in grads])

    x = torch.tensor([2.0, 1.0], requires_grad=True)
    y = torch.tensor([1.0, 3.0], requires_grad=True)

    z = x * y
    z_grad_fn = z.grad_fn
    handle1 = z_grad_fn.register_prehook(pre_hook1)
    handle2 = z_grad_fn.register_prehook(pre_hook2)
    z_grad_fn.register_prehook(pre_hook3)
    z.sum().backward(retain_graph=True)
    assert counter[0] == 3
    assert np.allclose(x.grad.numpy(), np.array([3.0, 9.0], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(y.grad.numpy(), np.array([6.0, 3.0], dtype=np.float32), 0.00001, 0.00001)

    handle1.remove()
    handle2.remove()
    z.sum().backward()
    assert counter[0] == 4
    assert np.allclose(x.grad.numpy(), np.array([5.0, 15.0], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(y.grad.numpy(), np.array([10.0, 5.0], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_grad_fn_register_pre_hook_return_error():
    """
    Feature: Test backward api
    Description: Test backward api grad_fn register_pre_hook, hook return incorrect format
    Expectation: Raise Runtime Error.
    """

    def pre_hook1(grads):
        return grads[0]

    def pre_hook2(grads):
        return grads * 2

    x = torch.tensor([3.0, 2.0], requires_grad=True)
    y = torch.tensor([1.0, 2.0], requires_grad=True)

    z = x * y
    z.grad_fn.register_prehook(pre_hook1)
    with pytest.raises(RuntimeError) as err:
        z.sum().backward()
    assert "should return a tuple of grad" in str(err.value)

    z = x + y
    z.grad_fn.register_prehook(pre_hook2)
    with pytest.raises(RuntimeError) as err:
        z.sum().backward()
    assert "returned incorrect length" in str(err.value)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_grad_fn_register_post_hook():
    """
    Feature: Test backward api
    Description: Test backward api grad_fn register_post_hook
    Expectation: Success.
    """

    counter = [0]

    def post_hook1(grad_inputs, grad_outputs):
        counter[0] += 1
        assert len(grad_outputs) == 1

    def post_hook2(grad_inputs, grad_outputs):
        counter[0] += 1
        return tuple([grad + 1.0 for grad in grad_inputs])

    def post_hook3(grad_inputs, grad_outputs):
        counter[0] += 1
        return tuple([grad * 2.0 for grad in grad_inputs])

    x = torch.tensor([2.0, 1.0], requires_grad=True)
    y = torch.tensor([1.0, 3.0], requires_grad=True)

    z = x + y
    out = z * x
    out_grad_fn = out.grad_fn
    out_grad_fn.register_hook(post_hook1)
    handle2 = out_grad_fn.register_hook(post_hook2)
    out_grad_fn.register_hook(post_hook3)

    out.sum().backward(retain_graph=True)
    assert counter[0] == 3
    assert np.allclose(x.grad.numpy(), np.array([14.0, 14.0], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(y.grad.numpy(), np.array([6.0, 4.0], dtype=np.float32), 0.00001, 0.00001)

    handle2.remove()
    out.sum().backward()
    assert counter[0] == 5
    assert np.allclose(x.grad.numpy(), np.array([24.0, 24.0], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(y.grad.numpy(), np.array([10.0, 6.0], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_grad_fn_register_post_hook_leaf():
    """
    Feature: Test backward api
    Description: Test backward api grad_fn register post hook on leaf node
    Expectation: Success.
    """

    x = torch.tensor([2.0, 1.0], requires_grad=True)
    y = torch.tensor([1.0, 3.0], requires_grad=True)

    def make_param_post_hook(param):
        def post_hook(_, grad_outputs):
            param.grad += grad_outputs[0]

        return post_hook

    x._grad_node.register_hook(make_param_post_hook(x))
    y._grad_node.register_hook(make_param_post_hook(y))

    out = x * y
    out.sum().backward()
    assert np.allclose(x.grad.numpy(), np.array([2.0, 6.0], dtype=np.float32), 0.00001, 0.00001)
    assert np.allclose(y.grad.numpy(), np.array([4.0, 2.0], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_hook_order():
    """
    Feature: Test backward api
    Description: Test backward api hook order
    Expectation: Success.
    """
    record = []

    def tensor_hook(grad_in):
        record.append(0)

    def pre_hook(grads):
        record.append(1)

    def post_hook(grad_inputs, grad_outputs):
        record.append(2)

    x = torch.tensor([2.0, 1.0], requires_grad=True)
    y = torch.tensor([1.0, 3.0], requires_grad=True)

    z = x * y
    z.register_hook(tensor_hook)
    z.grad_fn.register_prehook(pre_hook)
    z.grad_fn.register_hook(post_hook)
    z.retain_grad()

    out = z + z
    torch.autograd.grad((out,), (z,), grad_outputs=(torch.tensor([1.0, 1.0]),), retain_graph=True)
    assert record == [0]
    assert np.allclose(z.grad.numpy(), np.array([2.0, 2.0], dtype=np.float32), 0.00001, 0.00001)

    record.clear()
    z.register_hook(tensor_hook)
    z.sum().backward()
    assert record == [0, 0, 1, 2]


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_with_inputs():
    """
    Feature: Test backward api
    Description: Test backward api with inputs
    Expectation: Success.
    """
    x = torch.tensor([2.0, 1.0], requires_grad=True)
    y = x * x
    y.mul_(2.0)
    z = y * 2.0
    z.sum().backward(inputs=[y])
    assert x.grad is None
    assert np.allclose(y.grad.numpy(), np.array([2.0, 2.0], dtype=np.float32), 0.00001, 0.00001)
    with pytest.raises(RuntimeError) as err:
        y.sum().backward()
    assert "Try to backward the graph twice" in str(err.value)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_backward_detach():
    """
    Feature: Test backward api
    Description: Test backward api detach
    Expectation: Success.
    """

    x = torch.tensor([2.0, 1.0], requires_grad=True).npu()
    x_d = x.detach()

    assert not x_d.requires_grad
    x_d.add_(1.0)
    assert x._version == 1

    y = x + 2.0
    z = y.detach() + x * x
    z.sum().backward()
    assert np.allclose(x.grad.numpy(), np.array([6.0, 4.0], dtype=np.float32), 0.00001, 0.00001)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_grad_api():
    """
    Feature: Test grad api
    Description: Test grad api
    Expectation: Success.
    """
    x = torch.tensor([2.0, 1.0], requires_grad=True)
    y = torch.tensor([2.0, 2.0], requires_grad=True)
    z = x * x
    grads = torch.autograd.grad((z,), (x, y), grad_outputs=(torch.tensor([1.0, 1.0]),), retain_graph=False, create_graph=True, allow_unused=True)
    assert np.allclose(grads[0].numpy(), np.array([4.0, 2.0], dtype=np.float32), 0.00001, 0.00001)
    assert grads[1] is None
    h = grads[0] * z
    _ = torch.autograd.backward((h,), grad_tensors=(torch.tensor([1.0, 1.0]),), retain_graph=False, create_graph=True, inputs=(z,))
    assert z.grad is not None

    h = torch.tensor([2.0, 1.0], requires_grad=True)
    output = torch.split(h, 1, 0)
    z = output[0] * output[1]
    grads = torch.autograd.grad((z,), (output[0], output[1]), grad_outputs=(torch.tensor([1.0]),), retain_graph=False, create_graph=True, allow_unused=True)
    assert np.allclose(grads[0].numpy(), np.array([1.0]), 0.00001, 0.00001)
    assert np.allclose(grads[1].numpy(), np.array([2.0]), 0.00001, 0.00001)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_grad_node_release_stack_overflow():
    """
    Feature: Test stack overflow
    Description: Test stack overflow api
    Expectation: Success.
    """
    y = torch.tensor([1.0])
    for _ in range(160000):
        y = y + y * 0.1
    del y
