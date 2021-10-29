import pytest
import numpy as np
from mindspore import Tensor
from ..share.ops.nn.flatten_ops import FlattenFactory
from ..share.meta import AnyNetFactory
from ..share.ops.nn.flatten_ops import Flatten
from ..share.utils import allclose_nparray

'''
TEST_SUMMARY:test operator flatten input 5
'''


def test_flatten_input_1d():
    fact = FlattenFactory(input_shape=(5,), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator flatten input_shape (5, 1)
'''


def test_flatten_input_2d():
    fact = FlattenFactory(input_shape=(6, 125), dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator flatten input_shape (2, 3, 5)
'''


def test_flatten_input_3d():
    fact = FlattenFactory(input_shape=(2, 3, 5), dtype=np.bool)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator flatten input_shape 1024x256x7x7
'''


def test_flatten_input_4d():
    fact = FlattenFactory(input_shape=(1024, 256, 7, 7), dtype=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator flatten input_shape (1, 2, 3, 5, 12)
'''


def test_flatten_input_5d():
    fact = FlattenFactory(input_shape=(1, 2, 3, 5, 12), dtype=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator flatten input_shape (1, 16, 11, 2, 8, 7)
'''


def test_flatten_input_6d():
    fact = FlattenFactory(input_shape=(1, 16, 11, 2, 8, 7), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator flatten input_shape (2, 8, 9, 4, 6, 124, 4)
'''


def test_flatten_input_7d():
    fact = FlattenFactory(input_shape=(2, 8, 9, 4, 6, 124, 4), dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator flatten input_shape (2, 15, 1, 1)
'''


def test_flatten_input_2x15x1x1():
    fact = FlattenFactory(input_shape=(2, 15, 1, 1), dtype=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator flatten input None
'''


def test_flatten_input_none():
    input_param = None
    net = Flatten()
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        fact(input_param)


'''
TEST_SUMMARY:test operator flatten input string
'''


def test_flatten_input_str():
    input_param = "a"
    net = Flatten()
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        fact(input_param)


'''
TEST_SUMMARY:test operator flatten input string
'''


def test_flatten_input_list():
    input_param = [1, 2]
    net = Flatten()
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        fact(input_param)


'''
TEST_SUMMARY:test operator flatten input ndarray
'''


def test_flatten_input_ndarray():
    input_np = np.random.randn(2, 3, 4).astype(np.float32)
    net = Flatten()
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        fact(input_np)


'''
TEST_SUMMARY:test operator flatten input int
'''


def test_flatten_input_int():
    input_param = 88
    net = Flatten()
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        fact(input_param)


'''
TEST_SUMMARY:test operator flatten input shape (0,3,4)
'''


def test_flatten_input_shape_0_3_4():
    input_np = np.random.randn(0, 3, 4).astype(np.float32)
    input_me = Tensor(input_np)
    net = Flatten()
    fact = AnyNetFactory(net=net)
    with pytest.raises(ValueError):
        fact(input_me)


'''
TEST_SUMMARY:test operator flatten input datatype int8
'''


def test_flatten_input_data_type_int8():
    fact = FlattenFactory(input_shape=(1,), dtype=np.int8)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator flatten input datatype int16
'''


def test_flatten_input_data_type_int16():
    fact = FlattenFactory(input_shape=(12, 16), dtype=np.int16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator flatten input datatype int64
'''


def test_flatten_input_data_type_int64():
    fact = FlattenFactory(input_shape=(1, 3, 28), dtype=np.int64)
    ms_out = fact.forward_mindspore_impl()
    assert ms_out.dtype == np.int64
    std_out = fact.forward_pytorch_impl()
    allclose_nparray(std_out, ms_out, 0.001, 0.001)

    std_grad = fact.grad_pytorch_impl()
    ms_grad = fact.grad_mindspore_impl()
    assert ms_grad.dtype == np.int64
    allclose_nparray(std_grad, ms_grad, 0.001, 0.001)


'''
TEST_SUMMARY:test operator flatten input datatype uint8
'''


def test_flatten_input_data_type_uint8():
    fact = FlattenFactory(input_shape=(1, 3, 28, 8), dtype=np.uint8)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator flatten input datatype uint16
'''


def test_flatten_input_data_type_uint16():
    fact = FlattenFactory(input_shape=(1, 3, 4, 9, 3), dtype=np.uint16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator flatten input datatype uint32
'''


def test_flatten_input_data_type_uint32():
    fact = FlattenFactory(input_shape=(1, 1, 6, 4, 16, 8), dtype=np.uint32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator flatten input datatype uint64
'''


def test_flatten_input_data_type_uint64():
    fact = FlattenFactory(input_shape=(1, 3, 5, 7, 6, 8, 4), dtype=np.uint64)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator flatten input datatype float64
'''


def test_flatten_input_data_type_float64():
    fact = FlattenFactory(input_shape=(1, 3, 28, 28), dtype=np.float64)
    fact.forward_cmp()
    fact.grad_cmp()
