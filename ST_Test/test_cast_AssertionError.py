import numpy as np
import pytest
from mindspore.common import dtype as mstype
from mindspore.common.tensor import Tensor
from ..share import AnyNetFactory
from ..share.ops.primitive.cast_ops import CastMock


'''
12 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float16 to data_type complex128 误差很大，且是复现Cast的误差大
'''

def test_cast_float16_complex128_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float16)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()



    
'''
12 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float32 to data_type complex128 误差很大，且是复现Cast的误差大
'''

def test_cast_float32_complex128_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float32)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()



'''
12 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float64 to data_type complex64 误差很大，且是复现Cast的误差大
'''

def test_cast_float64_complex64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float64)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
12 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type bool to data_type complex64 no
'''

def test_cast_bool_complex64():
    input_x = Tensor(np.random.randint(2), mstype.bool_)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()
    
'''
12 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type complex128 to data_type complex64
'''

def test_cast_complex128_complex64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.complex128)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
13 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type complex64 to data_type complex128
'''

def test_cast_complex64_complex128_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.complex64)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()