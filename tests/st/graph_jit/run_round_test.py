import pytest
import numpy as onp
from mindspore import Tensor, jit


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
def jit_fallback_round_with_x_float():
    x = round(10.678)
    return x


@jit(mode="PIJit")
def jit_fallback_round_with_n_zero():
    x = round(10.678, 0)
    return x


@jit(mode="PIJit")
def jit_fallback_round_with_n_positive_int():
    x = round(10.678, 1)
    return x


@jit(mode="PIJit")
def jit_fallback_round_with_n_negative_int():
    x = round(10.678, -1)
    return x


@jit(mode="PIJit")
def jit_fallback_round_with_n_negative_int2():
    x = round(17.678, -1)
    return x


@jit(mode="PIJit")
def jit_fallback_round_with_n_none():
    x = round(10.678, None)
    return x


@jit
def fallback_round_with_x_float():
    x = round(10.678)
    return x


@jit
def fallback_round_with_n_zero():
    x = round(10.678, 0)
    return x


@jit
def fallback_round_with_n_positive_int():
    x = round(10.678, 1)
    return x


@jit
def fallback_round_with_n_negative_int():
    x = round(10.678, -1)
    return x


@jit
def fallback_round_with_n_negative_int2():
    x = round(17.678, -1)
    return x


@jit
def fallback_round_with_n_none():
    x = round(10.678, None)
    return x


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [jit_fallback_round_with_x_float])
@pytest.mark.parametrize('ms_func', [fallback_round_with_x_float])
def test_round_with_x_float(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for add in PYNATIVE mode
    Expectation: the result match
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [jit_fallback_round_with_n_zero])
@pytest.mark.parametrize('ms_func', [fallback_round_with_n_zero])
def test_round_with_n_zero(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for add in PYNATIVE mode
    Expectation: the result match
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [jit_fallback_round_with_n_positive_int])
@pytest.mark.parametrize('ms_func', [fallback_round_with_n_positive_int])
def test_round_with_n_positive_int(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for add in PYNATIVE mode
    Expectation: the result match
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=5, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [jit_fallback_round_with_n_negative_int])
@pytest.mark.parametrize('ms_func', [fallback_round_with_n_negative_int])
def test_round_with_n_negative_int(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for add in PYNATIVE mode
    Expectation: the result match
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [jit_fallback_round_with_n_negative_int2])
@pytest.mark.parametrize('ms_func', [fallback_round_with_n_negative_int2])
def test_round_with_n_negative_int2(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for add in PYNATIVE mode
    Expectation: the result match
    """
    res = func()
    ms_res = ms_func()
    match_array(res, ms_res, error=0, err_msg=str(ms_res))
