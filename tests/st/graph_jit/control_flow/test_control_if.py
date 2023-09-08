import pytest
import numpy as onp
from mindspore import jit, GraphJit

def match_array(actual, expected, error=0, err_msg=''):

    if isinstance(actual, int):
        actual = onp.asarray(actual)

    if isinstance(expected, (int, tuple)):
        expected = onp.asarray(expected)

    if error > 0:
        onp.testing.assert_almost_equal(
            actual, expected, decimal=error, err_msg=err_msg)
    else:
        onp.testing.assert_equal(actual, expected, err_msg=err_msg)


@GraphJit
def if_single_graphjit(factor):
    if factor:
        return 1
    return 0


@jit
def if_single_jit(factor):
    if factor:
        return 1
    return 0


def if_single_pynative(factor):
    if factor:
        return 1
    return 0


@GraphJit
def if_else_graphjit(factor):
    if factor:
        result = 1
    else:
        result = 0
    return result


@jit
def if_else_jit(factor):
    if factor:
        result = 1
    else:
        result = 0
    return result


def if_else_pynative(factor):
    if factor:
        result = 1
    else:
        result = 0
    return result


@GraphJit
def if_elif_graphjit(factor, factor2):
    result = -1
    if factor:
        result = 1
    elif factor2:
        result = 0
    return result

@jit
def if_elif_jit(factor, factor2):
    result = -1
    if factor:
        result = 1
    elif factor2:
        result = 0
    return result


def if_elif_pynative(factor, factor2):
    result = -1
    if factor:
        result = 1
    elif factor2:
        result = 0
    return result


@GraphJit
def if_elif_else_graphjit(factor, factor2):
    if factor:
        result = 1
    elif factor2:
        result = 2
    else:
        result = 0

    return result

@jit
def if_elif_else_jit(factor, factor2):
    if factor:
        result = 1
    elif factor2:
        result = 2
    else:
        result = 0

    return result


def if_elif_else_pynative(factor, factor2):
    if factor:
        result = 1
    elif factor2:
        result = 2
    else:
        result = 0

    return result


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [if_single_graphjit])
@pytest.mark.parametrize('ms_func', [if_single_jit])
@pytest.mark.parametrize('factor', [1])
@pytest.mark.parametrize('factor2', [0])
def test_if_single_int(func, ms_func, factor, factor2):
    """
    Feature: ALL TO ALL
    Description: test int factor cases for if single
    Expectation: the result match
    """
    res = func(factor)
    ms_res = ms_func(factor)
    match_array(res, ms_res, error=0, err_msg=str("if single int test error"))
    res2 = func(factor2)
    ms_res2 = ms_func(factor2)
    match_array(res2, ms_res2, error=0, err_msg=str("if single int test error"))


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [if_single_graphjit])
@pytest.mark.parametrize('ms_func', [if_single_jit])
@pytest.mark.parametrize('factor', [True])
@pytest.mark.parametrize('factor2', [False])
def test_if_single_bool(func, ms_func, factor, factor2):
    """
    Feature: ALL TO ALL
    Description: test bool factor cases for if single
    Expectation: the result match
    """
    res = func(factor)
    ms_res = ms_func(factor)
    match_array(res, ms_res, error=0, err_msg=str("if single bool test error"))
    res2 = func(factor2)
    ms_res2 = ms_func(factor2)
    match_array(res2, ms_res2, error=0, err_msg=str("if single bool test error"))


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [if_single_graphjit])
@pytest.mark.parametrize('pynative_func', [if_single_pynative])
@pytest.mark.parametrize('factor', ["11111"])
@pytest.mark.parametrize('factor2', [""])
def test_if_single_string(func, pynative_func, factor, factor2):
    """
    Feature: ALL TO ALL
    Description: test string factor cases for if single
    Expectation: the result match
    """
    res = func(factor)
    pynative_res = pynative_func(factor)
    match_array(res, pynative_res, error=0, err_msg=str("if single string test error"))
    res2 = func(factor2)
    pynative_res2 = pynative_func(factor2)
    match_array(res2, pynative_res2, error=0, err_msg=str("if single string test error"))


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [if_else_graphjit])
@pytest.mark.parametrize('ms_func', [if_else_jit])
@pytest.mark.parametrize('factor', [1])
@pytest.mark.parametrize('factor2', [0])
def test_if_else_int(func, ms_func, factor, factor2):
    """
    Feature: ALL TO ALL
    Description: test int factor cases for if else
    Expectation: the result match
    """
    res = func(factor)
    ms_res = ms_func(factor)
    match_array(res, ms_res, error=0, err_msg=str("if else int test error"))
    res2 = func(factor2)
    ms_res2 = ms_func(factor2)
    match_array(res2, ms_res2, error=0, err_msg=str("if else int test error"))


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [if_else_graphjit])
@pytest.mark.parametrize('ms_func', [if_else_jit])
@pytest.mark.parametrize('factor', [True])
@pytest.mark.parametrize('factor2', [False])
def test_if_else_bool(func, ms_func, factor, factor2):
    """
    Feature: ALL TO ALL
    Description: test bool factor cases for if else
    Expectation: the result match
    """
    res = func(factor)
    ms_res = ms_func(factor)
    match_array(res, ms_res, error=0, err_msg=str("if else bool test error"))
    res2 = func(factor2)
    ms_res2 = ms_func(factor2)
    match_array(res2, ms_res2, error=0, err_msg=str("if else bool test error"))


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [if_else_graphjit])
@pytest.mark.parametrize('pynative_func', [if_else_pynative])
@pytest.mark.parametrize('factor', ["11111"])
@pytest.mark.parametrize('factor2', [""])
def test_if_else_string(func, pynative_func, factor, factor2):
    """
    Feature: ALL TO ALL
    Description: test string factor cases for if else
    Expectation: the result match
    """
    res = func(factor)
    pynative_res = pynative_func(factor)
    match_array(res, pynative_res, error=0, err_msg=str("if else string test error"))
    res2 = func(factor2)
    pynative_res2 = pynative_func(factor2)
    match_array(res2, pynative_res2, error=0, err_msg=str("if else string test error"))


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [if_elif_graphjit])
@pytest.mark.parametrize('ms_func', [if_elif_jit])
@pytest.mark.parametrize('factor', [1])
@pytest.mark.parametrize('factor2', [0])
def test_if_elif_int(func, ms_func, factor, factor2):
    """
    Feature: ALL TO ALL
    Description: test int factor cases for if elif
    Expectation: the result match
    """
    res = func(factor, factor2)
    ms_res = ms_func(factor, factor2)
    match_array(res, ms_res, error=0, err_msg=str("if elif int test error"))
    res2 = func(factor2, factor)
    ms_res2 = ms_func(factor2, factor)
    match_array(res2, ms_res2, error=0, err_msg=str("if elif int test error"))


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [if_elif_graphjit])
@pytest.mark.parametrize('ms_func', [if_elif_jit])
@pytest.mark.parametrize('factor', [True])
@pytest.mark.parametrize('factor2', [False])
def test_if_elif_bool(func, ms_func, factor, factor2):
    """
    Feature: ALL TO ALL
    Description: test bool factor cases for if elif
    Expectation: the result match
    """
    res = func(factor, factor2)
    ms_res = ms_func(factor, factor2)
    match_array(res, ms_res, error=0, err_msg=str("if elif bool test error"))
    res2 = func(factor2, factor)
    ms_res2 = ms_func(factor2, factor)
    match_array(res2, ms_res2, error=0, err_msg=str("if elif bool test error"))


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [if_elif_graphjit])
@pytest.mark.parametrize('pynative_func', [if_elif_pynative])
@pytest.mark.parametrize('factor', ["11111"])
@pytest.mark.parametrize('factor2', [""])
def test_if_elif_string(func, pynative_func, factor, factor2):
    """
    Feature: ALL TO ALL
    Description: test string factor cases for if elif
    Expectation: the result match
    """
    res = func(factor, factor2)
    pynative_res = pynative_func(factor, factor2)
    match_array(res, pynative_res, error=0, err_msg=str("if elif string test error"))
    res2 = func(factor2, factor)
    pynative_res2 = pynative_func(factor2, factor)
    match_array(res2, pynative_res2, error=0, err_msg=str("if elif string test error"))


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [if_elif_else_graphjit])
@pytest.mark.parametrize('ms_func', [if_elif_else_jit])
@pytest.mark.parametrize('factor', [1])
@pytest.mark.parametrize('factor2', [2])
@pytest.mark.parametrize('factor0', [0])
def test_if_elif_int2(func, ms_func, factor, factor2, factor0):
    """
    Feature: ALL TO ALL
    Description: test int factor cases for if elif else
    Expectation: the result match
    """
    res = func(factor, factor2)
    ms_res = ms_func(factor, factor2)
    match_array(res, ms_res, error=0, err_msg=str("if elif else int test error"))
    res2 = func(factor0, factor2)
    ms_res2 = ms_func(factor0, factor2)
    match_array(res2, ms_res2, error=0, err_msg=str("if elif else int test error"))
    res3 = func(factor0, factor0)
    ms_res3 = ms_func(factor0, factor0)
    match_array(res3, ms_res3, error=0, err_msg=str("if elif else int test error"))


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [if_elif_else_graphjit])
@pytest.mark.parametrize('ms_func', [if_elif_else_jit])
@pytest.mark.parametrize('factor', [True])
@pytest.mark.parametrize('factor2', [False])
def test_if_elif_bool2(func, ms_func, factor, factor2):
    """
    Feature: ALL TO ALL
    Description: test bool factor cases for if elif else
    Expectation: the result match
    """
    res = func(factor, factor2)
    ms_res = ms_func(factor, factor2)
    match_array(res, ms_res, error=0, err_msg=str("if elif else bool test error"))
    res2 = func(factor2, factor)
    ms_res2 = ms_func(factor2, factor)
    match_array(res2, ms_res2, error=0, err_msg=str("if elif else bool test error"))
    res3 = func(factor2, factor2)
    ms_res3 = ms_func(factor2, factor2)
    match_array(res3, ms_res3, error=0, err_msg=str("if elif else bool test error"))


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [if_elif_else_graphjit])
@pytest.mark.parametrize('pynative_func', [if_elif_else_pynative])
@pytest.mark.parametrize('factor', ["11111"])
@pytest.mark.parametrize('factor2', ["22222"])
@pytest.mark.parametrize('factor0', [""])
def test_if_elif_string2(func, pynative_func, factor, factor2, factor0):
    """
    Feature: ALL TO ALL
    Description: test string factor cases for if elif else
    Expectation: the result match
    """
    res = func(factor, factor0)
    pynative_res = pynative_func(factor, factor2)
    match_array(res, pynative_res, error=0, err_msg=str("if elif else string test error"))
    res2 = func(factor0, factor2)
    pynative_res2 = pynative_func(factor0, factor2)
    match_array(res2, pynative_res2, error=0, err_msg=str("if elif else string test error"))
    res3 = func(factor0, factor0)
    pynative_res3 = pynative_func(factor0, factor0)
    match_array(res3, pynative_res3, error=0, err_msg=str("if elif else string test error"))
