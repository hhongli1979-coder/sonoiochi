import pytest
import numpy as onp
from mindspore import numpy as np
from mindspore import Tensor, jit, context
import mindspore.ops as ops


def match_array(actual, expected, error=0, err_msg=''):

    if isinstance(actual, int):
        actual = onp.asarray(actual)

    if isinstance(actual, Tensor):
        actual = actual.asnumpy()

    if isinstance(expected, (int, tuple)):
        expected = onp.asarray(expected)

    if isinstance(expected, Tensor):
        expected = expected.asnumpy()

    if error > 0:
        onp.testing.assert_almost_equal(
            actual, expected, decimal=error, err_msg=err_msg)
    else:
        onp.testing.assert_equal(actual, expected, err_msg=err_msg)


@jit(mode="PIJit")
def func_with_anotion(a, b):
    x = a[0][0] + b[0][0]
    if a[0][0] > b[0][0]:
        a = a + x
    else:
        a = a - x
    matmul = ops.MatMul()
    out = matmul(a, b)
    return out


def grad_func(x, y, z):
    x = x * z
    grad_op = ops.GradOperation()
    gradient_function = grad_op(func_with_anotion)
    return gradient_function(x, y)


def func(a, b):
    x = a[0][0] + b[0][0]
    if a[0][0] > b[0][0]:
        a = a + x
    else:
        a = a - x
    matmul = ops.MatMul()
    out = matmul(a, b)
    return out


@jit(mode="PIJit")
def grad_func_with_anotion(x, y, z):
    x = x * z
    grad_op = ops.GradOperation()
    gradient_function = grad_op(func)
    return gradient_function(x, y)


@jit
def ms_func_with_anotion(a, b):
    x = a[0][0] + b[0][0]
    if a[0][0] > b[0][0]:
        a = a + x
    else:
        a = a - x
    matmul = ops.MatMul()
    out = matmul(a, b)
    return out


def ms_grad_func(x, y, z):
    x = x * z
    grad_op = ops.GradOperation()
    gradient_function = grad_op(ms_func_with_anotion)
    return gradient_function(x, y)


def ms_func(a, b):
    x = a[0][0] + b[0][0]
    if a[0][0] > b[0][0]:
        a = a + x
    else:
        a = a - x
    matmul = ops.MatMul()
    out = matmul(a, b)
    return out


@jit
def ms_grad_func_with_anotion(x, y, z):
    x = x * z
    grad_op = ops.GradOperation()
    gradient_function = grad_op(ms_func)
    return gradient_function(x, y)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func1', [grad_func])
@pytest.mark.parametrize('ms_func1', [ms_grad_func])
@pytest.mark.parametrize('x', [Tensor([[0.5, 0.6, 0.4], [1.2, 1.3, 1.1], [2.1, 1.2, 3.3]], dtype=np.float32)])
@pytest.mark.parametrize('y', [Tensor([[0.01, 0.3, 1.1], [0.1, 0.2, 1.3], [2.1, 1.2, 3.3]], dtype=np.float32)])
@pytest.mark.parametrize('z', [Tensor(np.array([1.0], np.float32))])
def test_backward_1(func1, ms_func1, x, y, z):
    """
    Feature: ALL TO ALL
    Description: test cases for function backward in PYNATIVE mode
    Expectation: the result match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    res = func1(x, y, z)
    ms_res = ms_func1(x, y, z)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func2', [grad_func])
@pytest.mark.parametrize('ms_func2', [ms_grad_func])
@pytest.mark.parametrize('x', [Tensor([[0.5, 0.6, 0.4], [1.2, 1.3, 1.1], [2.1, 1.2, 3.3]], dtype=np.float32)])
@pytest.mark.parametrize('y', [Tensor([[0.01, 0.3, 1.1], [0.1, 0.2, 1.3], [2.1, 1.2, 3.3]], dtype=np.float32)])
@pytest.mark.parametrize('z', [Tensor(np.array([1.0], np.float32))])
def test_backward_2(func2, ms_func2, x, y, z):
    """
    Feature: ALL TO ALL
    Description: test cases for function backward in GRAPH mode
    Expectation: the result match
    """
    context.set_context(mode=context.GRAPH_MODE)
    res = func2(x, y, z)
    ms_res = ms_func2(x, y, z)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func3', [grad_func_with_anotion])
@pytest.mark.parametrize('ms_func3', [ms_grad_func_with_anotion])
@pytest.mark.parametrize('x', [Tensor([[0.5, 0.6, 0.4], [1.2, 1.3, 1.1], [2.1, 1.2, 3.3]], dtype=np.float32)])
@pytest.mark.parametrize('y', [Tensor([[0.01, 0.3, 1.1], [0.1, 0.2, 1.3], [2.1, 1.2, 3.3]], dtype=np.float32)])
@pytest.mark.parametrize('z', [Tensor(np.array([1.0], np.float32))])
def test_backward_3(func3, ms_func3, x, y, z):
    """
    Feature: ALL TO ALL
    Description: test cases for function backward in PYNATIVE mode
    Expectation: the result match
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    res = func3(x, y, z)
    ms_res = ms_func3(x, y, z)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func4', [grad_func_with_anotion])
@pytest.mark.parametrize('ms_func4', [ms_grad_func_with_anotion])
@pytest.mark.parametrize('x', [Tensor([[0.5, 0.6, 0.4], [1.2, 1.3, 1.1], [2.1, 1.2, 3.3]], dtype=np.float32)])
@pytest.mark.parametrize('y', [Tensor([[0.01, 0.3, 1.1], [0.1, 0.2, 1.3], [2.1, 1.2, 3.3]], dtype=np.float32)])
@pytest.mark.parametrize('z', [Tensor(np.array([1.0], np.float32))])
def test_backward_4(func4, ms_func4, x, y, z):
    """
    Feature: ALL TO ALL
    Description: test cases for function backward in GRAPH mode
    Expectation: the result match
    """
    context.set_context(mode=context.GRAPH_MODE)
    res = func4(x, y, z)
    ms_res = ms_func4(x, y, z)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))
