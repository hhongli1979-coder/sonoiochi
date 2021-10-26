from ..share.ops.primitive.invert_ops import InvertFactory
from mindspore.ops import operations as op
import numpy as np
import pytest

'''
TEST_SUMMARY: test operator Invert, input_shape=(1,), dtype=int16
'''


def test_invert_input_256():
    input_shape = (256,)
    fact = InvertFactory(input_shape, dtype=np.int16)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator Invert, input_shape=(256, 256), dtype=uint16
'''


def test_invert_input_256x256():
    input_shape = (256, 256)
    fact = InvertFactory(input_shape, dtype=np.uint16)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator Invert, input_shape=(128,8,1), dtype=int16
'''


def test_invert_input_128x8x1():
    input_shape = (128, 8, 1)
    fact = InvertFactory(input_shape, dtype=np.int16)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator Invert, input_shape=(32, 16, 8, 4), dtype=int16
'''


def test_invert_input_32x16x8x4():
    input_shape = (32, 26, 8, 4)
    fact = InvertFactory(input_shape, dtype=np.uint16)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator Invert, input_shape=(32, 8, 16, 8, 32), dtype=int16
'''


def test_invert_input_32x8x16x8x32():
    input_shape = (32, 8, 16, 8, 32)
    fact = InvertFactory(input_shape, dtype=np.int16)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator Invert, input_shape=(8,8,16,32,8,16), dtype=int16
'''


def test_invert_input_8x8x16x32x8x16():
    input_shape = (8, 8, 16, 32, 8, 16)
    fact = InvertFactory(input_shape, dtype=np.int16)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator Invert, input_shape=(32, 8, 16, 8, 32), dtype=int16
'''


def test_invert_input_8x2x4x128x1x16x7():
    input_shape = (8, 2, 4, 128, 1, 16, 7)
    fact = InvertFactory(input_shape, dtype=np.int16)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator Invert, input_shape=(2, 2), dtype=int32
'''


def test_invert_input_2x2_int32():
    input_shape = (2, 2)
    fact = InvertFactory(input_shape, dtype=np.int32)
    with pytest.raises(TypeError) as err:
        fact.forward_mindspore_impl()
    assert "For 'Invert', the type of 'x_dtype' should be one of Tensor[Int16], " \
           "Tensor[UInt16], but got Tensor[Int32]" in str(err.value)


'''
TEST_SUMMARY: test operator Invert, input_shape=(2, 2), dtype=uint32
'''


def test_invert_input_2x2_uint32():
    input_shape = (2, 2)
    fact = InvertFactory(input_shape, dtype=np.uint32)
    with pytest.raises(TypeError) as err:
        fact.forward_mindspore_impl()
    assert "For 'Invert', the type of 'x_dtype' should be one of Tensor[Int16], " \
           "Tensor[UInt16], but got Tensor[UInt32] ." in str(err.value)


'''
TEST_SUMMARY: test operator Invert, input_shape=(2, 2), dtype=float32
'''


def test_invert_input_2x2_float32():
    input_shape = (2, 2)
    fact = InvertFactory(input_shape, dtype=np.float32)
    with pytest.raises(TypeError) as err:
        fact.forward_mindspore_impl()
    assert "For 'Invert', the type of 'x_dtype' should be one of Tensor[Int16], " \
           "Tensor[UInt16], but got Tensor[Float32]" in str(err.value)


'''
TEST_SUMMARY: test operator Invert, input_shape=np, dtype=int16
'''


def test_invert_input_not_tensor():
    input_shape = (2, 2)
    dtype = np.int16
    input_np = np.random.randn(*input_shape).astype(dtype)
    net = op.Invert()
    with pytest.raises(TypeError):
        net(input_np)


'''
TEST_SUMMARY: test operator Invert, input_shape=list, dtype=int16
'''


def test_invert_input_list():
    input1 = list(np.array([2, 4]).astype(np.int16))
    net = op.Invert()
    with pytest.raises(TypeError):
        net(input1)


'''
TEST_SUMMARY: test operator Invert, input_shape=tuple, dtype=int16
'''


def test_invert_input_tuple():
    input1 = tuple(np.array([2, 4]).astype(np.int16))
    net = op.Invert()
    with pytest.raises(TypeError):
        net(input1)
