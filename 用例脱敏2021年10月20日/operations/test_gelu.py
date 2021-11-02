from ..share.ops.primitive.gelu_ops import GeLUFactory
from ..share.ops.primitive.gelu_ops import GeLU
import numpy as np
import pytest

'''
TEST_SUMMARY:test operator gelu, input=4D
'''


def test_gelu_input_1x5x7x7():
    fact = GeLUFactory(input_shape=(1, 5, 7, 7))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator gelu, input=1D
'''


def test_gelu_input_1():
    fact = GeLUFactory(input_shape=(1,))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator gelu, input=2D
'''


def test_gelu_input_2x3():
    fact = GeLUFactory(input_shape=(2, 3))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator gelu, input=2D, dtype=float16
'''


def test_gelu_input_128x4096():
    fact = GeLUFactory(input_shape=(128, 4096), dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator gelu, input=3D
'''


def test_gelu_input_2x3x5():
    fact = GeLUFactory(input_shape=(2, 3, 5))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator gelu, input=5D
'''


def test_gelu_input_2x3x5x4x3():
    fact = GeLUFactory(input_shape=(2, 3, 5, 4, 3))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator gelu, input=6D, dtype=float16
'''


def test_gelu_input_2x3x5x4x3x2_dtype_fp16():
    fact = GeLUFactory(input_shape=(2, 3, 5, 4, 3, 2), dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator gelu, input=7D
'''


def test_gelu_input_2x3x5x4x3x2():
    fact = GeLUFactory(input_shape=(2, 3, 5, 4, 3, 2, 1))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator gelu, input=4D, dtype=np.int32
'''


def test_gelu_input_2x3x5x7():
    fact = GeLUFactory(input_shape=(2, 3, 5, 7), dtype=np.int32)
    with pytest.raises(TypeError) as err:
        fact.forward_mindspore_impl()
    assert "must be a type of" in str(err.value)


'''
TEST_SUMMARY:test operator gelu, input=4D, dtype=np.int64
'''


def test_gelu_input_10240x1024():
    fact = GeLUFactory(input_shape=(10240, 1024), dtype=np.int64)
    with pytest.raises(TypeError) as err:
        fact.forward_mindspore_impl()
    assert "must be a type of" in str(err.value)


'''
TEST_SUMMARY:test operator gelu, input=2D,shape in bert net
'''


def test_gelu_input_10240x768():
    fact = GeLUFactory(input_shape=(10240, 768))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator gelu, input=2D,shape in bert net
'''


def test_gelu_input_1024x3072():
    fact = GeLUFactory(input_shape=(1024, 3072))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator gelu, input=None
'''


def test_gelu_input_none():
    net = GeLU()
    with pytest.raises(TypeError):
        net(None)


'''
TEST_SUMMARY:test operator gelu, input为空
'''


def test_gelu_input_null():
    net = GeLU()
    with pytest.raises(TypeError):
        net()
