import pytest
import numpy as onp
from mindspore import numpy as np
from mindspore import Tensor, jit, GraphJit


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


@GraphJit
def add(a, b):
    return a + b


@jit
def jit_add(a, b):
    return a + b


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [add])
@pytest.mark.parametrize('ms_func', [jit_add])
@pytest.mark.parametrize('a', [1])
@pytest.mark.parametrize('b', [100])
def test_int_add(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for add in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [add])
@pytest.mark.parametrize('ms_func', [jit_add])
@pytest.mark.parametrize('a', [1.0])
@pytest.mark.parametrize('b', [100.0])
def test_float_add(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for add in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [add])
@pytest.mark.parametrize('ms_func', [jit_add])
@pytest.mark.parametrize('a', [2.0])
@pytest.mark.parametrize('b', [Tensor(np.ones((2, 3)).astype(np.float32))])
def test_float_tensor_add(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for add in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [add])
@pytest.mark.parametrize('ms_func', [jit_add])
@pytest.mark.parametrize('a', [Tensor(np.ones((2, 3)).astype(np.float32))])
@pytest.mark.parametrize('b', [Tensor(np.ones((2, 3)).astype(np.float32))])
def test_tensor_add(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for add in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [add])
@pytest.mark.parametrize('ms_func', [jit_add])
@pytest.mark.parametrize('a', [(1, 2, 3)])
@pytest.mark.parametrize('b', [(4, 5, 6)])
def test_tuple_add(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for add in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [add])
@pytest.mark.parametrize('ms_func', [jit_add])
@pytest.mark.parametrize('a', ["Hello"])
@pytest.mark.parametrize('b', ["World"])
def test_string_add(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for add in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = a + b
    match_array(res, ms_res, error=0, err_msg=str(ms_res))
