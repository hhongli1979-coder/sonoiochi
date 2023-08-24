import pytest
import numpy as onp
from mindspore import numpy as np
from mindspore import Tensor, jit


def match_array(actual, expected, error=0, err_msg=''):

    if isinstance(actual, (int, bool)):
        actual = onp.asarray(actual)

    if isinstance(expected, (int, bool)):
        expected = onp.asarray(expected)

    if error > 0:
        onp.testing.assert_almost_equal(
            actual, expected, decimal=error, err_msg=err_msg)
    else:
        onp.testing.assert_equal(actual, expected, err_msg=err_msg)


@jit(mode="PIJit")
def in_contains(a, b):
    return a in b


@jit
def jit_in_contains(a, b):
    return a in b


@jit(mode="PIJit")
def not_in_contains(a, b):
    return a not in b


@jit
def jit_not_in_contains(a, b):
    return a not in b


@jit(mode="PIJit")
def in_contains_string():
    a = "1"
    b = "123"
    return a in b


@jit
def jit_in_contains_string():
    a = "1"
    b = "123"
    return a in b


@jit(mode="PIJit")
def not_in_contains_string():
    a = "1"
    b = "123"
    return a not in b


@jit
def jit_not_in_contains_string():
    a = "1"
    b = "123"
    return a not in b


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [in_contains])
@pytest.mark.parametrize('ms_func', [jit_in_contains])
@pytest.mark.parametrize('a', [1])
@pytest.mark.parametrize('b', [[1, 2, 3]])
def test_int_in_list(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for in key word in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [not_in_contains])
@pytest.mark.parametrize('ms_func', [jit_not_in_contains])
@pytest.mark.parametrize('a', [1])
@pytest.mark.parametrize('b', [[1, 2, 3]])
def test_int_not_in_list(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for in key word in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [in_contains])
@pytest.mark.parametrize('ms_func', [jit_in_contains])
@pytest.mark.parametrize('a', [1])
@pytest.mark.parametrize('b', [{1: 1, 2: 2}])
def test_int_in_dict(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for in key word in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [not_in_contains])
@pytest.mark.parametrize('ms_func', [jit_not_in_contains])
@pytest.mark.parametrize('a', [1])
@pytest.mark.parametrize('b', [{1: 1, 2: 2}])
def test_int_not_in_dict(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for in key word in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [in_contains])
@pytest.mark.parametrize('ms_func', [jit_in_contains])
@pytest.mark.parametrize('a', [1])
@pytest.mark.parametrize('b', [(1, 2, 3)])
def test_in_contains_tuple(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for in key word in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [not_in_contains])
@pytest.mark.parametrize('ms_func', [jit_not_in_contains])
@pytest.mark.parametrize('a', [1])
@pytest.mark.parametrize('b', [(1, 2, 3)])
def test_not_in_contains_tuple(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for in key word in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [in_contains])
@pytest.mark.parametrize('ms_func', [jit_in_contains])
@pytest.mark.parametrize('a', [Tensor(np.ones((2, 3)).astype(np.float32))])
@pytest.mark.parametrize('b', [Tensor(np.array([[1, 2, 3], [4, 5, 6]], dtype='float32'))])
def test_in_contains_tensor_list(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for in key word in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, [a, b])
    ms_res = ms_func(a, [a, b])
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [not_in_contains])
@pytest.mark.parametrize('ms_func', [jit_not_in_contains])
@pytest.mark.parametrize('a', [Tensor(np.ones((2, 3)).astype(np.float32))])
@pytest.mark.parametrize('b', [Tensor(np.array([[1, 2, 3], [4, 5, 6]], dtype='float32'))])
def test_not_in_contains_tensor_list(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for in key word in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, [a, b])
    ms_res = ms_func(a, [a, b])
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [in_contains_string])
@pytest.mark.parametrize('ms_func', [jit_in_contains_string])
def test_in_contains_string(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for in key word in PYNATIVE mode
    Expectation: the result match
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [not_in_contains_string])
@pytest.mark.parametrize('ms_func', [jit_not_in_contains_string])
def test_not_in_contains_string(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for in key word in PYNATIVE mode
    Expectation: the result match
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))
