import pytest
import numpy as onp
from mindspore import numpy as np
from mindspore import ops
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
def mul(a, b):
    return a * b


@jit
def jit_mul(a, b):
    return a * b


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', [11])
@pytest.mark.parametrize('b', [10])
def test_int_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', [10.0])
@pytest.mark.parametrize('b', [11.0])
def test_float_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', [20])
@pytest.mark.parametrize('b', [11.0])
def test_int_float_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', [2.0])
@pytest.mark.parametrize('b', [Tensor(np.ones((2, 3)).astype(np.float32))])
def test_float_tensor_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', [Tensor(ops.fill(np.float32, (2, 3), 8))])
@pytest.mark.parametrize('b', [2.0])
def test_tensor_float_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', [Tensor(ops.fill(np.float32, (2, 3), 8))])
@pytest.mark.parametrize('b', [Tensor(np.ones((2, 3)).astype(np.float32))])
def test_tensor_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', [(1.0, 2.0, 3.0)])
@pytest.mark.parametrize('b', [Tensor(np.ones((2, 3)).astype(np.float32))])
def test_tuple_tensor_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', [Tensor(np.ones((2, 3)).astype(np.float32))])
@pytest.mark.parametrize('b', [(1.0, 2.0, 3.0)])
def test_tensor_tuple_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', [[1.0, 2.0, 3.0]])
@pytest.mark.parametrize('b', [Tensor(np.ones((2, 3)).astype(np.float32))])
def test_list_tensor_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', [Tensor(np.ones((2, 3)).astype(np.float32))])
@pytest.mark.parametrize('b', [[1.0, 2.0, 3.0]])
def test_tensor_list_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', [(1.0, 2.0, 3.0)])
@pytest.mark.parametrize('b', [3])
def test_tuple_number_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', [2])
@pytest.mark.parametrize('b', [(1.0, 2.0, 3.0)])
def test_number_tuple_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', [[1.0, 2.0, 3.0]])
@pytest.mark.parametrize('b', [3])
def test_list_number_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', [2])
@pytest.mark.parametrize('b', [[1.0, 2.0, 3.0]])
def test_number_list_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = ms_func(a, b)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', ["Hello"])
@pytest.mark.parametrize('b', [3])
def test_string_number_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = a * b
    match_array(res, ms_res, error=0, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [mul])
@pytest.mark.parametrize('ms_func', [jit_mul])
@pytest.mark.parametrize('a', [3])
@pytest.mark.parametrize('b', ["Hello"])
def test_number_string_mul(func, ms_func, a, b):
    """
    Feature: ALL TO ALL
    Description: test cases for mul in PYNATIVE mode
    Expectation: the result match
    """
    res = func(a, b)
    ms_res = a * b
    match_array(res, ms_res, error=0, err_msg=str(ms_res))
