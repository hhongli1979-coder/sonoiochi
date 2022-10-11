import numpy as np
import pytest
from mindspore.common import dtype as mstype
from mindspore.common.tensor import Tensor
from ..share import AnyNetFactory
from ..share.ops.primitive.cast_ops import CastMock

'''
Unit Complex
'''
'''
1 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float16 to data_type complex64 ok
'''

def test_cast_float16_complex64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float16)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
2 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float16 to data_type complex128 no
'''

def test_cast_float16_complex128_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float16)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()


'''
3 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float32 to data_type complex64 ok
'''

def test_cast_float32_complex64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float32)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
4 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float32 to data_type complex128 no
'''

def test_cast_float32_complex128_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float32)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()


'''
5 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float64 to data_type complex64 no
'''

def test_cast_float64_complex64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float64)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
6 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float64 to data_type complex128 ok
'''

def test_cast_float64_complex128_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float64)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
7 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type bool to data_type complex64 no
'''

def test_cast_bool_complex64():
    input_x = Tensor(np.random.randint(2), mstype.bool_)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
8 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type bool to data_type complex128 
'''

def test_cast_bool_complex128():
    input_x = Tensor(np.random.randint(2), mstype.bool_)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
9 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type complex128 to data_type complex64 no
'''

def test_cast_complex128_complex64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.complex128)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
10 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type complex64 to data_type complex128 no
'''

def test_cast_complex64_complex128_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.complex64)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
11 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint8 to data_type complex64 no
'''

def test_cast_uint8_complex64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint8)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
12 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint8 to data_type complex128 no
'''

def test_cast_uint8_complex128_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint8)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
13 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint16 to data_type complex64 no
'''

def test_cast_uint16_complex64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint16)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
14 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint16 to data_type complex128 no
'''

def test_cast_uint16_complex128_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint16)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp() 

'''
15 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint32 to data_type complex64 no注册
'''

def test_cast_uint32_complex64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint32)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
16 TEST_SUMMARY:test operator cast with input shape (2, 4, 8, and data_type uint32 to data_type complex128 no注册
'''

def test_cast_uint32_complex128_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint32)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp() 

'''
17 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint64 to data_type complex64 no注册
'''

def test_cast_uint64_complex64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint64)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
18 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint64 to data_type complex128 no注册
'''

def test_cast_uint64_complex128_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint64)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp() 

'''
19 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int8 to data_type complex64 no注册
'''

def test_cast_int8_complex64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int8)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
20 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int8 to data_type complex128 no注册
'''

def test_cast_int8_complex128_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int8)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
21 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int16 to data_type complex64 no注册
'''

def test_cast_int16_complex64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int16)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
22 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int16 to data_type complex128 no注册
'''

def test_cast_int16_complex128_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int16)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
23 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int32 to data_type complex64 no注册
'''

def test_cast_int32_complex64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int32)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
24 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int32 to data_type complex128 no注册
'''

def test_cast_int32_complex128_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int32)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
25 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int64 to data_type complex64 no注册
'''

def test_cast_int64_complex64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int64)
    test_type = mstype.complex64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
26 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int64 to data_type complex128 no注册
'''

def test_cast_int64_complex128_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int64)
    test_type = mstype.complex128
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

