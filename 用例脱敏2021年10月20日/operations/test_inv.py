from ..share.ops.primitive.inv_ops import InvFactory
from ..share.ops.primitive.inv_ops import Inv
import numpy as np
import pytest

'''
TEST_SUMMARY: test operator Inv, input_shape=(2, 2), dtype=fp32
'''


def test_inv_input_2x2():
    input_shape = (2, 2)
    fact = InvFactory(input_shape, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test operator Inv, input_shape=(256,), dtype=fp32
'''


def test_inv_input_256():
    input_shape = (256,)
    fact = InvFactory(input_shape, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test operator Inv, input_shape=(256, 256), dtype=fp32
'''


def test_inv_input_256x256():
    input_shape = (256, 256)
    fact = InvFactory(input_shape, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test operator Inv, input_shape=(256, 256, 256), dtype=fp32
'''


def test_inv_input_256x256x256():
    input_shape = (256, 256, 256)
    fact = InvFactory(input_shape, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test operator Inv, input_shape=(32, 16, 8, 4), dtype=fp32
'''


def test_inv_input_32x16x8x4():
    input_shape = (32, 26, 8, 4)
    fact = InvFactory(input_shape, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test operator Inv, input_shape=(32, 8, 16, 8, 32), dtype=fp32
'''


def test_inv_input_32x8x16x8x32():
    input_shape = (32, 8, 16, 8, 32)
    fact = InvFactory(input_shape, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test operator Inv, input_shape=(3, 2, 8, 16, 8, 3, 2), dtype=fp32
'''


def test_inv_input_3x2x8x16x8x3x2():
    input_shape = (3, 2, 8, 16, 8, 3, 2)
    fact = InvFactory(input_shape, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test operator Inv, input_shape=(4, 8), dtype=fp16
'''


def test_inv_input_4x8_fp16():
    input_shape = (4, 8)
    fact = InvFactory(input_shape, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test operator Inv, input_shape=(4, 8), dtype=int32
'''


def test_inv_input_4x8_int32():
    input_shape = (4, 8)
    fact = InvFactory(input_shape, dtype=np.int32)
    fact.forward_mindspore_impl()
    fact.grad_mindspore_impl()


'''
TEST_SUMMARY: test operator Inv, input_shape=(4, 8), dtype=uint16
'''


def test_inv_input_4x8_uint16():
    input_shape = (4, 8)
    fact = InvFactory(input_shape, dtype=np.uint16)
    with pytest.raises(TypeError) as err:
        fact.forward_mindspore_impl()
    assert "For 'Inv', the type of 'x_dtype' should be one of Tensor[Float16], " \
           "Tensor[Float32], Tensor[Int32], but got Tensor[UInt16]" in str(err.value)


'''
TEST_SUMMARY: test operator Inv, input_shape=(4, 8), dtype=int8
'''


def test_inv_input_4x8_int8():
    input_shape = (4, 8)
    fact = InvFactory(input_shape, dtype=np.int8)
    with pytest.raises(TypeError) as err:
        fact.forward_mindspore_impl()
    assert "For 'Inv', the type of 'x_dtype' should be one of Tensor[Float16]," \
           " Tensor[Float32], Tensor[Int32], but got Tensor[Int8]" in str(err.value)


'''
TEST_SUMMARY: test operator Inv, input_shape=(4, 8), dtype=fp64
'''


def test_inv_input_4x8_fp64():
    input_shape = (4, 8)
    fact = InvFactory(input_shape, dtype=np.float64)
    with pytest.raises(TypeError) as err:
        fact.forward_mindspore_impl()
    assert "For 'Inv', the type of 'x_dtype' should be one of Tensor[Float16], " \
           "Tensor[Float32], Tensor[Int32], but got Tensor[Float64]" in str(err.value)


'''
TEST_SUMMARY: test operator Inv, input_shape=np, dtype=fp32
'''


def test_inv_input_not_tensor():
    input_shape = (2, 2)
    dtype = np.float32
    input_np = np.random.randn(*input_shape).astype(dtype)
    net = Inv()
    with pytest.raises(TypeError):
        fact = net(input_np)


'''
TEST_SUMMARY: test operator Inv, input_shape=list, dtype=fp32
'''


def test_inv_input_list():
    input_list = [2, 4]
    net = Inv()
    with pytest.raises(TypeError):
        fact = net(input_list)


'''
TEST_SUMMARY: test operator Inv, input_shape=tuple, dtype=fp32
'''


def test_inv_input_tuple():
    input_shape = (1, 2)
    net = Inv()
    with pytest.raises(TypeError):
        fact = net(input_shape)
