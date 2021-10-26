from ..share.ops.primitive.applygradientdescent_ops import ApplyGradientDescentFactory
import numpy as np
from mindspore import Tensor
import pytest

'''
TEST_SUMMARY: test operator ApplyGradientDescent, input_shape=(3, 3)
'''


# 忽略 python3.8 环境
def test_applygradientdescent_input_shape_3x3():
    fact = ApplyGradientDescentFactory(var_shape=(3, 3), alpha=1.0, delta=(3, 3), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyGradientDescent, input_shape=(16, 1024)
'''


# 忽略 python3.8 环境
def test_applygradientdescent_input_shape_16x1024():
    fact = ApplyGradientDescentFactory(var_shape=(16, 1024), alpha=0.5, delta=(16, 1024),
                                       dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyGradientDescent, input_shape=(8, 16, 8)
'''


# 忽略 python3.8 环境
def test_applygradientdescent_input_shape_8x16x8():
    fact = ApplyGradientDescentFactory(var_shape=(8, 16, 8), alpha=2.0, delta=(8, 16, 8),
                                       dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyGradientDescent, input_shape=(8, 16, 32, 16)
'''


# 忽略 python3.8 环境
def test_applygradientdescent_input_shape_8x16x32x16():
    fact = ApplyGradientDescentFactory(var_shape=(8, 16, 32, 16), alpha=2.0, delta=(8, 16, 32, 16),
                                       dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyGradientDescent, input_shape=(8, 16, 32, 16, 8)
'''


# 忽略 python3.8 环境
def test_applygradientdescent_input_shape_8x16x32x16x8():
    fact = ApplyGradientDescentFactory(var_shape=(8, 16, 32, 16, 8), alpha=1.5,
                                       delta=(8, 16, 32, 16, 8), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyGradientDescent, input_shape=(3, 3), fp16
'''


# 忽略 python3.8 环境
def test_applygradientdescent_input_shape_3x3_fp16():
    fact = ApplyGradientDescentFactory(var_shape=(3, 3), alpha=1.0, delta=(3, 3), dtype=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyGradientDescent, input_shape=(3, 3), parameter negative
'''


# 忽略 python3.8 环境
def test_applygradientdescent_input_shape_3x3_parameter_negative():
    fact = ApplyGradientDescentFactory(var_shape=(3, 3), alpha=-1.5, delta=(3, 3), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyGradientDescent, delta not equle with input_shape
'''


def test_applygradientdescent_input_shape_3x3_delta_2x2():
    fact = ApplyGradientDescentFactory(var_shape=(3, 3), alpha=1.0, delta=(2, 2), dtype=np.float32)
    with pytest.raises(ValueError) as err:
        fact.forward_cmp()
    assert "should be = var" in str(err.value)


'''
TEST_SUMMARY: test operator ApplyGradientDescent, var not Parameter
'''


# 忽略 PyNative 模式
@pytest.mark.parametrize("var", [1, (0.2,), [3], Tensor(0.1)])
def test_applygradientdescent_var_not_parameter(var):
    fact = ApplyGradientDescentFactory(var_shape=(3, 3), alpha=1.0, delta=(3, 3), dtype=np.float32)
    var_ms = var
    with pytest.raises(TypeError) as err:
        fact.forward_mindspore_impl(var_ms)
    assert "should be a Parameter" in str(err.value)


'''
TEST_SUMMARY: test operator ApplyGradientDescent, alpha is int
'''


def test_applygradientdescent_input_shape_3x3_alpha_1():
    fact = ApplyGradientDescentFactory(var_shape=(3, 3), alpha=1, delta=(3, 3), dtype=np.float32)
    with pytest.raises(TypeError):
        fact.forward_cmp()
