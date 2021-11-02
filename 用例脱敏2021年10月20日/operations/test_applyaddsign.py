from ..share.ops.primitive.applyaddsign_ops import ApplyAddSignFactory
import numpy as np
import pytest

'''
TEST_SUMMARY: test operator ApplyAddSign, input_shape=(3, 3)
'''


def test_forward_applyaddsign_input_shape_3x3():
    fact = ApplyAddSignFactory(var_shape=(3, 3), m_shape=(3, 3), lr=0.001, alpha=1.0,
                               sign_decay=0.99, beta=0.9, grad=(3, 3), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyAddSign, input_shape=(16, 1024)
'''


def test_forward_applyaddsign_input_shape_16x1024():
    fact = ApplyAddSignFactory(var_shape=(16, 1024), m_shape=(16, 1024), lr=0.02, alpha=0.5,
                               sign_decay=1.0, beta=2.0, grad=(16, 1024), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyAddSign, input_shape=(8, 16, 8)
'''


def test_forward_applyaddsign_input_shape_8x16x8():
    fact = ApplyAddSignFactory(var_shape=(8, 16, 8), m_shape=(8, 16, 8), lr=0.001, alpha=1.0,
                               sign_decay=0.99, beta=0.9, grad=(8, 16, 8), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyAddSign, input_shape=(3, 3), fp16
'''


def test_forward_applyaddsign_input_shape_3x3_fp16():
    fact = ApplyAddSignFactory(var_shape=(3, 3), m_shape=(3, 3), lr=0.001, alpha=1.0,
                               sign_decay=0.99, beta=0.9, grad=(3, 3), dtype=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyAddSign, input_shape=(3, 3), parameter negative
'''


def test_forward_applyaddsign_input_shape_3x3_parameter_negative():
    fact = ApplyAddSignFactory(var_shape=(3, 3), m_shape=(3, 3), lr=-0.001, alpha=-1.0,
                               sign_decay=-0.99, beta=-0.9, grad=(3, 3), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyAddSign, m not equle with input_shape
'''


def test_forward_applyaddsign_input_shape_3x3_m_2x2():
    fact = ApplyAddSignFactory(var_shape=(3, 3), m_shape=(2, 2), lr=0.001, alpha=1.0,
                               sign_decay=0.99, beta=0.9, grad=(3, 3), dtype=np.float32)
    with pytest.raises(ValueError) as err:
        out = fact.forward_mindspore_impl()
    assert "should be = var_shape" in str(err.value)


'''
TEST_SUMMARY: test operator ApplyAddSign, grad not equle with input_shape
'''


def test_forward_applyaddsign_input_shape_3x3_grad_2x2():
    fact = ApplyAddSignFactory(var_shape=(3, 3), m_shape=(3, 3), lr=0.001, alpha=1.0,
                               sign_decay=0.99, beta=0.9, grad=(2, 2), dtype=np.float32)
    with pytest.raises(ValueError) as err:
        out = fact.forward_mindspore_impl()
    assert "should be = var_shape" in str(err.value)


'''
TEST_SUMMARY: test operator ApplyAddSign, lr is int
'''


def test_forward_applyaddsign_input_shape_3x3_lr_1():
    fact = ApplyAddSignFactory(var_shape=(3, 3), m_shape=(3, 3), lr=1, alpha=1.0, sign_decay=0.99,
                               beta=0.9, grad=(3, 3), dtype=np.float32)
    with pytest.raises(TypeError):
        out = fact.forward_mindspore_impl()


'''
TEST_SUMMARY: test operator ApplyAddSign, alpha is int
'''


def test_forward_applyaddsign_input_shape_3x3_alpha_1():
    fact = ApplyAddSignFactory(var_shape=(3, 3), m_shape=(3, 3), lr=0.001, alpha=1, sign_decay=0.99,
                               beta=0.9, grad=(3, 3), dtype=np.float32)
    with pytest.raises(TypeError):
        out = fact.forward_mindspore_impl()


'''
TEST_SUMMARY: test operator ApplyAddSign, sign_decay is int
'''


def test_forward_applyaddsign_input_shape_3x3_sign_decay_1():
    fact = ApplyAddSignFactory(var_shape=(3, 3), m_shape=(3, 3), lr=0.001, alpha=1.0, sign_decay=1,
                               beta=0.9, grad=(3, 3), dtype=np.float32)
    with pytest.raises(TypeError):
        out = fact.forward_mindspore_impl()


'''
TEST_SUMMARY: test operator ApplyAddSign, beta is int
'''


def test_forward_applyaddsign_input_shape_3x3_beta_1():
    fact = ApplyAddSignFactory(var_shape=(3, 3), m_shape=(3, 3), lr=0.001, alpha=1.0,
                               sign_decay=0.99, beta=1, grad=(3, 3), dtype=np.float32)
    with pytest.raises(TypeError):
        out = fact.forward_mindspore_impl()
