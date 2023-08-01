import pytest
import numpy as onp
from mindspore import Tensor, jit, context, GraphJit, jit_class
from mindspore.nn import Cell
import mindspore.nn as nn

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
        onp.testing.assert_almost_equal(actual, expected, decimal=error, err_msg=err_msg)
    else:
        onp.testing.assert_equal(actual, expected, err_msg=err_msg)

class StaticTestCall():
    def __init__(self):
        self.a = 2

    def __call__(self, x):
        return self.a * x

@jit_class
class MSTestCall():
    def __init__(self):
        self.a = 2

    def __call__(self, x):
        return self.a * x

class StaticTestAttribute():
    def __init__(self):
        self.a = 2
        self.b = 3.5

@jit_class
class MSTestAttribute():
    def __init__(self):
        self.a = 2
        self.b = 3.5

class StaticTestMethod():
    id = 0
    def __init__(self, a):
        self.a = a

    def func(self):
        self.id = self.id + self.a
        return self.id

@jit_class
class MSTestMethod():
    id = 0
    def __init__(self, a):
        self.a = a

    def func(self):
        self.id = self.id + self.a
        return self.id


@GraphJit
def call_class():
    net  = StaticTestCall()
    res = net(2)
    return res
    
@GraphJit
def class_attribute():
    net  = StaticTestAttribute()
    return net.a * net.b

@GraphJit
def class_attribute2():
    net  = StaticTestAttribute()
    net.a = 3
    net.b = 2.5
    return net.a * net.b

@GraphJit
def class_method():
    net = StaticTestMethod(1)
    return net.func()

def ms_call_class():
    net  = MSTestCall()
    res = net(2)
    return res

def ms_class_attribute():
    net  = MSTestAttribute()
    return net.a * net.b

def ms_class_attribute2():
    net  = MSTestAttribute()
    net.a = 3
    net.b = 2.5
    return net.a * net.b

def ms_class_method():
    net = MSTestMethod(1)
    return net.func()

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [call_class])
@pytest.mark.parametrize('ms_func', [ms_call_class])
def test_parser_calss1(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    TEST_SUMMARY: test __call__ function in class
    """
    res = func()
    ms_res = ms_func()

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [class_attribute])
@pytest.mark.parametrize('ms_func', [ms_class_attribute])
def test_parser_calss2(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    TEST_SUMMARY: test use attribute in class
    """
    res = func()
    ms_res = ms_func()

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [class_attribute2])
@pytest.mark.parametrize('ms_func', [ms_class_attribute2])
def test_parser_calss3(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    TEST_SUMMARY: test modified attribute in class
    """
    res = func()
    ms_res = ms_func()

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [class_method])
@pytest.mark.parametrize('ms_func', [ms_class_method])
def test_parser_calss3(func, ms_func):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    TEST_SUMMARY: test method in class
    """
    res = func()
    ms_res = ms_func()
