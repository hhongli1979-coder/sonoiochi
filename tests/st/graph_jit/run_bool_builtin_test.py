import pytest
import numpy as onp
from mindspore import Tensor, jit, context, GraphJit
import mindspore.nn as nn

def match_array(actual, expected, error=0, err_msg=''):
    if isinstance(actual, (int, bool)):
        actual = onp.asarray(actual)

    if isinstance(expected, (int, bool)):
        expected = onp.asarray(expected)

    if error > 0:
        onp.testing.assert_almost_equal(actual, expected, decimal=error, err_msg=err_msg)
    else:
        onp.testing.assert_equal(actual, expected, err_msg=err_msg)

@GraphJit
def fallback_bool_empty():
    res = bool()
    return res

@GraphJit
def fallback_bool_int():
    res = bool(int)
    return res

@GraphJit
def fallback_bool_zero():
    res = bool(0)
    return res

@GraphJit
def fallback_bool_no_zero():
    res = bool(1)
    return res

@GraphJit
def fallback_bool_list():
    res = bool([1, 2, 3, 4])
    return res

@GraphJit
def fallback_bool_tuple():
    res = bool((1, 2))
    return res

@GraphJit
def fallback_bool_empty_list():
    res = bool([])
    return res

@GraphJit
def fallback_bool_empty_tuple():
    res = bool(tuple())
    return res

@GraphJit
def fallback_bool_str():
    res = bool("123")
    return res

@GraphJit
def fallback_bool_numpy(a):
    res = bool(a)
    return res

@GraphJit
def fallback_bool_complex():
    res1 = bool(complex(0, 0))
    res2 = bool(complex(1, 0))
    res3 = bool(complex(0, 1))
    return res1, res2, res3

@GraphJit
def fallback_bool_none():
    res = bool(None)
    return res

@GraphJit
def fallback_bool_tensor(a, b, c, d):
    res1 = bool(a)
    res2 = bool(b)
    res3 = bool(c)
    res4 = bool(d)
    return res1, res2, res3, res4

@jit
def ms_fallback_bool_empty():
    res = bool()
    return res

@jit
def ms_fallback_bool_int():
    res = bool(int)
    return res

@jit
def ms_fallback_bool_zero():
    res = bool(0)
    return res

@jit
def ms_fallback_bool_no_zero():
    res = bool(1)
    return res

@jit
def ms_fallback_bool_list():
    res = bool([1, 2, 3, 4])
    return res

@jit
def ms_fallback_bool_tuple():
    res = bool((1, 2))
    return res

@jit
def ms_fallback_bool_empty_list():
    res = bool([])
    return res

@jit
def ms_fallback_bool_empty_tuple():
    res = bool(tuple())
    return res

@jit
def ms_fallback_bool_str():
    res = bool("123")
    return res

@jit
def ms_fallback_bool_numpy():
    res = bool(onp.array(1.5))
    return res

@jit
def ms_fallback_bool_complex():
    res1 = bool(complex(0, 0))
    res2 = bool(complex(1, 0))
    res3 = bool(complex(0, 1))
    return res1, res2, res3

@jit
def ms_fallback_bool_none():
    res = bool(None)
    return res

@jit
def ms_fallback_bool_tensor(a, b, c, d):
    res1 = bool(a)
    res2 = bool(b)
    res3 = bool(c)
    res4 = bool(d)
    return res1, res2, res3, res4

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [fallback_bool_empty])
@pytest.mark.parametrize('ms_func', [ms_fallback_bool_empty])
def test_bool1(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    Test Steps:
    1. Test bool() in PYNATIVE mode
    2. output bool
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [fallback_bool_int])
@pytest.mark.parametrize('ms_func', [ms_fallback_bool_int])
def test_bool2(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    Test Steps:
    1. Test bool() in PYNATIVE mode with int builtin class
    2. output bool
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [fallback_bool_zero])
@pytest.mark.parametrize('ms_func', [ms_fallback_bool_zero])
def test_bool3(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    Test Steps:
    1. Test bool() in PYNATIVE mode with int number 0
    2. output bool
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [fallback_bool_no_zero])
@pytest.mark.parametrize('ms_func', [ms_fallback_bool_no_zero])
def test_bool3(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    Test Steps:
    1. Test bool() in PYNATIVE mode with int number 1
    2. output bool
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [fallback_bool_list])
@pytest.mark.parametrize('ms_func', [ms_fallback_bool_list])
def test_bool4(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    Test Steps:
    1. Test bool() in PYNATIVE mode with list
    2. output bool
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [fallback_bool_tuple])
@pytest.mark.parametrize('ms_func', [ms_fallback_bool_tuple])
def test_bool5(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    Test Steps:
    1. Test bool() in PYNATIVE mode with tuple
    2. output bool
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [fallback_bool_empty_list])
@pytest.mark.parametrize('ms_func', [ms_fallback_bool_empty_list])
def test_bool6(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    Test Steps:
    1. Test bool() in PYNATIVE mode with empty list
    2. output bool
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [fallback_bool_empty_tuple])
@pytest.mark.parametrize('ms_func', [ms_fallback_bool_empty_tuple])
def test_bool6(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    Test Steps:
    1. Test bool() in PYNATIVE mode with empty tuple
    2. output bool
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [fallback_bool_str])
@pytest.mark.parametrize('ms_func', [ms_fallback_bool_str])
def test_bool7(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    Test Steps:
    1. Test bool() in PYNATIVE mode with string
    2. output bool
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [fallback_bool_numpy])
@pytest.mark.parametrize('ms_func', [ms_fallback_bool_numpy])
@pytest.mark.parametrize('a', [onp.array([1.5])])
def test_bool8(func, ms_func, a):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    Test Steps:
    1. Test bool() in PYNATIVE mode with numpy
    2. output bool
    3. ms_func cannot use numpy parameter and func cannot use builtin function
     """
    res = func(a)
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [fallback_bool_complex])
@pytest.mark.parametrize('ms_func', [ms_fallback_bool_complex])
def test_bool9(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    Test Steps:
    1. Test bool() in PYNATIVE mode with complex
    2. output bool
     """
    res = func()
    ms_res = ms_func()
    match_array(res[0], ms_res[0], error=0, err_msg=str(ms_res))
    match_array(res[1], ms_res[1], error=0, err_msg=str(ms_res))
    match_array(res[2], ms_res[2], error=0, err_msg=str(ms_res))

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [fallback_bool_none])
@pytest.mark.parametrize('ms_func', [ms_fallback_bool_none])
def test_bool10(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    Test Steps:
    1. Test bool() in PYNATIVE mode with None
    2. output bool
     """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [fallback_bool_tensor])
@pytest.mark.parametrize('ms_func', [ms_fallback_bool_tensor])
@pytest.mark.parametrize('a', [Tensor([1])])
@pytest.mark.parametrize('b', [Tensor([0])])
@pytest.mark.parametrize('c', [Tensor(1), Tensor(2)])
@pytest.mark.parametrize('d', (Tensor(0), Tensor(0)))
def test_bool11(func, ms_func, a, b, c, d):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    Test Steps:
    1. Test bool() in PYNATIVE mode with tensor
    2. output bool
     """
    res = func(a, b, c, d)
    ms_res = ms_func(a, b, c, d)
    match_array(res[0], ms_res[0], error=0, err_msg=str(ms_res))
    match_array(res[1], ms_res[1], error=0, err_msg=str(ms_res))
    match_array(res[2], ms_res[2], error=0, err_msg=str(ms_res))
    match_array(res[3], ms_res[3], error=0, err_msg=str(ms_res))
