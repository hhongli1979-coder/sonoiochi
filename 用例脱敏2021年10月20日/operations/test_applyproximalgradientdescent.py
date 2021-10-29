import numpy as np
from ..share.ops.primitive.applyproximalgradientdescent_ops import \
    ApplyProximalGradientDescentFactory
import pytest

'''
TEST_SUMMARY:test operator applyproximalgradientdescent with var_shape=(2, 3),delta_shape=(2, 3),
delta dtype is float32
'''


def test_applyproximalgradientdescent_forward_2x3_fp32():
    fact = ApplyProximalGradientDescentFactory(var_shape=(2, 3), delta_shape=(2, 3), alpha=0.01,
                                               l1=0.0, l2=0.0,
                                               dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with var_shape=(2, 3),delta_shape=(2, 3),
delta dtype is float16
'''


def test_applyproximalgradientdescent_forward_2x3_fp16():
    fact = ApplyProximalGradientDescentFactory(var_shape=(2, 3), delta_shape=(2, 3), alpha=0.01,
                                               l1=0.0, l2=0.0,
                                               dtype=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with var_shape=(4, 8, 12),
delta_shape=(4, 8, 12),delta dtype is float32
'''


def test_applyproximalgradientdescent_forward_4x8x12_fp32():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 12), delta_shape=(4, 8, 12),
                                               alpha=0.01, l1=0.0, l2=0.0,
                                               dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with var_shape=(4, 8, 12),
delta_shape=(4, 8, 12),delta dtype is float16
'''


def test_applyproximalgradientdescent_forward_4x8x12_fp16():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 12), delta_shape=(4, 8, 12),
                                               alpha=0.01, l1=0.0, l2=0.0,
                                               dtype=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with var_shape=(4, 8, 16, 32), 
delta_shape=(4, 8, 16, 32),delta dtype is float32
'''


def test_applyproximalgradientdescent_forward_4x8x16x32_fp32_l1():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 16, 32), delta_shape=(4, 8, 16, 32),
                                               alpha=0.01, l1=0.0,
                                               l2=0.0, dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with var_shape=(4, 8, 16, 32), 
delta_shape=(4, 8, 16, 32), delta dtype is float16
'''


def test_applyproximalgradientdescent_forward_4x8x16x32_fp16():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 16, 32), delta_shape=(4, 8, 16, 32),
                                               alpha=0.01, l1=0.0,
                                               l2=0.0, dtype=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with var_shape=(4, 8, 16, 32), 
delta_shape=(4, 8, 16, 32), delta dtype is float32
'''


def test_applyproximalgradientdescent_forward_4x8x16x32_fp32():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 16, 32), delta_shape=(4, 8, 16, 32),
                                               alpha=0.01, l1=0.5,
                                               l2=0.5, dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with var_shape=(4, 16, 16, 32, 64),
delta_shape=(4,16,16,32,64),delta dtype is float32
'''


def test_applyproximalgradientdescent_forward_4x16x16x32x64_fp32():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 16, 16, 32, 64),
                                               delta_shape=(4, 16, 16, 32, 64),
                                               alpha=0.01, l1=0.5, l2=0.5, dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with var_shape=(4, 8, 16, 32), 
delta_shape=(4, 8, 16, 32), delta dtype is int32
'''


def test_applyproximalgradientdescent_forward_delta_dtype_int32():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 16, 32), delta_shape=(4, 8, 16, 32),
                                               alpha=0.01, l1=0.0,
                                               l2=0.0, dtype=np.int32)
    fact.forward_cmp()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with var_shape=(4, 8, 16, 32),
 delta_shape=(4, 8, 16, 32), delta dtype is bool
'''


def test_applyproximalgradientdescent_forward_delta_dtype_bool():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 16, 32), delta_shape=(4, 8, 16, 32),
                                               alpha=0.01, l1=0.0,
                                               l2=0.0, dtype=np.bool)
    fact.forward_cmp()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with var_shape=(4, 8, 16, 32),
 delta_shape=(4, 8, 16, 32), delta dtype is float64
'''


def test_applyproximalgradientdescent_delta_dtype_fp64():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 16, 32), delta_shape=(4, 8, 16, 32),
                                               alpha=0.01, l1=0.0,
                                               l2=0.0, dtype=np.float64)
    with pytest.raises(RuntimeError) as err:
        fact.forward_mindspore_impl()
    assert "The writable arg type is not equal to the largest type, so can not cast automatically" \
           in str(err.value)


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with alpha is tuple
'''


def test_applyproximalgradientdescent_alpha_tuple():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 16, 32), delta_shape=(4, 8, 16, 32),
                                               alpha=(1, 1),
                                               l1=0.0, l2=0.0, dtype=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with alpha is int
'''


def test_applyproximalgradientdescent_alpha_int():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 16, 32), delta_shape=(4, 8, 16, 32),
                                               alpha=1, l1=0.0,
                                               l2=0.0, dtype=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with l1 is tuple
'''


def test_applyproximalgradientdescent_l1_tuple():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 16, 32), delta_shape=(4, 8, 16, 32),
                                               alpha=0.01,
                                               l1=(1, 1), l2=0.0, dtype=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with l1 is int
'''


def test_applyproximalgradientdescent_l1_int():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 16, 32), delta_shape=(4, 8, 16, 32),
                                               alpha=0.01, l1=1,
                                               l2=0.0, dtype=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with l2 is tuple
'''


def test_applyproximalgradientdescent_l2_tuple():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 16, 32), delta_shape=(4, 8, 16, 32),
                                               alpha=0.01, l1=0.0,
                                               l2=(1, 1), dtype=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with l2 is int
'''


def test_applyproximalgradientdescent_l2_int():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 16, 32), delta_shape=(4, 8, 16, 32),
                                               alpha=0.01, l1=0.0,
                                               l2=1, dtype=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with var_shape and delta_shape not same
'''


def test_applyproximalgradientdescent_var_delta_shape_not_same():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 16, 32),
                                               delta_shape=(2, 16, 64, 128), alpha=0.01,
                                               l1=0.0, l2=0.0, dtype=np.float32)
    with pytest.raises(ValueError) as err:
        fact.forward_mindspore_impl()
    assert "For 'ApplyProximalGradientDescent', the 'delta shape' should be = " \
           "var shape: [4, 8, 16, 32], but got [2, 16, 64, 128]." in str(err.value)


'''
TEST_SUMMARY:test operator applyproximalgradientdescent with var_shape=(4, 8, 16, 32), 
delta_shape=(4, 8, 16, 32), delta dtype is int64
'''


def test_applyproximalgradientdescent_forward_delta_dtype_int64():
    fact = ApplyProximalGradientDescentFactory(var_shape=(4, 8, 16, 32), delta_shape=(4, 8, 16, 32),
                                               alpha=0.01, l1=0.0,
                                               l2=0.0, dtype=np.int64)
    fact.forward_cmp()
