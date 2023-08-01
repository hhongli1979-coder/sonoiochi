import pytest
import numpy as onp
import mindspore.nn as nn
from mindspore.common.initializer import Normal
from mindspore import GraphJit, context, Tensor, jit
from mindspore import numpy as np
from mindspore.ops import operations as P

def match_array(actual, expected, error=0, err_msg=''):
    if isinstance(actual, (int, float, tuple)):
        actual = onp.asarray(actual)

    if isinstance(expected, (int, float, tuple)):
        expected = onp.asarray(expected)

    if error > 0:
        onp.testing.assert_almost_equal(actual, expected, decimal=error, err_msg=err_msg)
    else:
        onp.testing.assert_equal(actual, expected, err_msg=err_msg)

@GraphJit
def fallback_float_and_int():
    res1 = float(5)
    res2 = float(5.0)
    res3 = int(5)
    res4 = int(5.0)
    return res1, res2, res3, res3

@GraphJit
def fallback_float_and_int_empty():
    res1 = float()
    res2 = int()
    return res1, res2

@jit
def ms_fallback_float_and_int():
    res1 = float(5)
    res2 = float(5.0)
    res3 = int(5)
    res4 = int(5.0)
    return res1, res2, res3, res3

@jit
def ms_fallback_float_and_int_empty():
    res1 = float()
    res2 = int()
    return res1, res2

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [fallback_float_and_int])
@pytest.mark.parametrize('ms_func', [ms_fallback_float_and_int])
def test_int_float_1(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    Test Steps:
    1. Test float(), int() in PYNATIVE mode
    2. output tuple
     """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [fallback_float_and_int_empty])
@pytest.mark.parametrize('ms_func', [ms_fallback_float_and_int_empty])
def test_int_float_2(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    Test Steps:
    1. Test float(), int() in PYNATIVE mode
    2. output tuple
     """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))

