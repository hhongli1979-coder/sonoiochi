from ..share.ops.primitive.rint_ops import RintFactory
from ..share.meta import AnyNetFactory
import numpy as np
from mindspore import Tensor
from ..share.ops.primitive.rint_ops import Rint
from ..share.utils import allclose_nparray
import pytest

'''
TEST_SUMMARY:test operator rint with input shape 32, and data_type float32
'''


def test_rint_input_32():
    fact = RintFactory(input_shape=(32,), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:test operator rint with input shape 32x8, and data_type float32
'''


def test_rint_input_32x8():
    fact = RintFactory(input_shape=(32, 8), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:test operator rint with input shape 64x128x32, and data_type float16
When the type of the parameter x of tensorflow is equal to float16, the error is reported as:LLVM
ERROR: 64-bit code requested on a subtarget that doesn't support it
'''


def test_rint_input_64x128x32():
    fact = RintFactory(input_shape=(64, 128, 32), dtype=np.float16)
    fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator rint with input shape 64x128x1x12, and data_type float32
'''


def test_rint_input_64x128x1x12():
    fact = RintFactory(input_shape=(64, 128, 1, 12), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:test operator rint with input shape 64x128x1x12x2, and data_type float32
'''


def test_rint_input_64x128x1x12x2():
    fact = RintFactory(input_shape=(64, 128, 1, 12, 2), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:test operator rint with input shape 64x128x1x12x2x8, and data_type float16
When the type of the parameter x of tensorflow is equal to float16, the error is reported as:LLVM
ERROR: 64-bit code requested on a subtarget that doesn't support it
'''


def test_rint_input_64x128x1x12x2x8():
    fact = RintFactory(input_shape=(64, 128, 1, 12, 2, 8), dtype=np.float16)
    fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator rint with input shape 64x128x1x12x2x8x2, and data_type float32
'''


def test_rint_input_64x128x1x12x2x8x2():
    fact = RintFactory(input_shape=(64, 128, 1, 12, 2, 8, 2), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:test operator rint with ndarray ([0.5, 1.5, 2.5, 3.5, 4.5])
'''


def test_rint_input_ndarray_5():
    input_np = np.array([0.5, 1.5, 2.5, 3.5, 4.5]).astype(np.float32)
    net = Rint()
    fact = AnyNetFactory(net=net)
    out_me = fact(Tensor(input_np)).asnumpy()
    out_numpy = np.around(input_np)
    allclose_nparray(out_numpy, out_me, 0, 0)


'''
TEST_SUMMARY:test operator rint with ndarray ([0.37, 1.64])
'''


def test_rint_input_ndarray_2():
    input_np = np.array([0.37, 1.64]).astype(np.float16)
    net = Rint()
    fact = AnyNetFactory(net=net)
    out_me = fact(Tensor(input_np)).asnumpy()
    out_numpy = np.around(input_np)
    allclose_nparray(out_numpy, out_me, 0, 0)


'''
TEST_SUMMARY:test operator rint with input shape 32x8, and data_type float64
For 'Rint' type of `x` should be in [Tensor[Float16], Tensor[Float32]]
'''


def test_rint_input_32x8_float64():
    fact = RintFactory(input_shape=(32, 8), dtype=np.float64)
    with pytest.raises(TypeError) as err:
        fact.forward_mindspore_impl()
    assert "For 'Rint', the type of 'x' should be one of Tensor[Float16], Tensor[Float32], " \
           "but got Tensor[Float64]" in str(err.value)


'''
TEST_SUMMARY:test operator rint with input shape 32x8, and data_type int32
For 'Rint' type of `x` should be in [Tensor[Float16], Tensor[Float32]]
'''


def test_rint_input_32x8_int32():
    fact = RintFactory(input_shape=(32, 8), dtype=np.int32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator rint with input shape 32x8, and data_type int8
For 'Rint' type of `x` should be in [Tensor[Float16], Tensor[Float32]]
'''


def test_rint_input_32x8_float64_int8():
    fact = RintFactory(input_shape=(32, 8), dtype=np.int8)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator rint with input type float
For 'Rint' type of `x` should be in [Tensor[Float16], Tensor[Float32]]
'''


def test_rint_input_float():
    input_data = 1.0
    net = Rint()
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        fact(input_data)
