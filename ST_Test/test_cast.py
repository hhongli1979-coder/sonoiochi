import numpy as np
import pytest
from mindspore.common import dtype as mstype
from mindspore.common.tensor import Tensor
from ..share import AnyNetFactory
from ..share.ops.primitive.cast_ops import CastMock

'''
Unit1 Test Type uint8
'''

'''
1 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint8 to data_type uint16
'''

def test_cast_uint8_uint16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint8)
    test_type = mstype.uint16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
2 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint8 to data_type uint32
'''

def test_cast_uint8_uint32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint8)
    test_type = mstype.uint32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
3 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint8 to data_type uint64
'''

def test_cast_uint8_uint64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint8)
    test_type = mstype.uint64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
4 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint8 to data_type int8
'''

def test_cast_uint8_int8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint8)
    test_type = mstype.int8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
5 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint8 to data_type int16
'''

def test_cast_uint8_int16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint8)
    test_type = mstype.int16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
8 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint8 to data_type int32
'''

def test_cast_uint8_int32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint8)
    test_type = mstype.int32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
9 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint8 to data_type int64
with some problem
'''

def test_cast_uint8_int64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint8)
    test_type = mstype.int64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
10 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint8 to data_type float16
'''

def test_cast_uint8_float16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint8)
    test_type = mstype.float16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
11 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint8 to data_type float32
'''

def test_cast_uint8_float32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint8)
    test_type = mstype.float32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
12 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint8 to data_type float64
'''

def test_cast_uint8_float64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint8)
    test_type = mstype.float64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
13 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint8 to data_type bool
'''

def test_cast_uint8_bool_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint8)
    test_type = mstype.bool_
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
Unit2 Test Type uint16
'''

'''
1 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint16 to data_type uint8
'''

def test_cast_uint16_uint8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint16)
    test_type = mstype.uint8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
3 TEST_SUMMARY:test operator cast with input shape (2, 4, 8, and data_type uint16 to data_type uint32
'''

def test_cast_uint16_uint32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint16)
    test_type = mstype.uint32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
4 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint16 to data_type uint64
'''

def test_cast_uint16_uint64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint16)
    test_type = mstype.uint64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
5 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint16 to data_type int8
'''

def test_cast_uint16_int8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint16)
    test_type = mstype.int8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
6 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint16 to data_type int16
'''

def test_cast_uint16_int16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint16)
    test_type = mstype.int16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
7 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint16 to data_type int32
'''

def test_cast_uint16_int32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint16)
    test_type = mstype.int32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
8 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint16 to data_type int64
'''

def test_cast_uint16_int64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint16)
    test_type = mstype.int64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
9 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint16 to data_type float16
'''

def test_cast_uint16_float16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint16)
    test_type = mstype.float16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
10 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint16 to data_type float32
'''

def test_cast_uint16_float32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint16)
    test_type = mstype.float32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
11 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint16 to data_type float64
'''

def test_cast_uint16_float64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint16)
    test_type = mstype.float64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
12 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint16 to data_type bool
'''

def test_cast_uint16_bool_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint16)
    test_type = mstype.bool_
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
Unit3 Test Type uint32
'''

'''
1 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint32 to data_type uint8
'''

def test_cast_uint32_uint8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint32)
    test_type = mstype.uint8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
2 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint32 to data_type uint16
'''

def test_cast_uint32_uint16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint32)
    test_type = mstype.uint16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()


'''
4 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint32 to data_type uint64
'''

def test_cast_uint32_uint64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint32)
    test_type = mstype.uint64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
5 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint32 to data_type int8
'''

def test_cast_uint32_int8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint32)
    test_type = mstype.int8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
6 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint32 to data_type int16
'''

def test_cast_uint32_int16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint32)
    test_type = mstype.int16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
7 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint32 to data_type int32
'''

def test_cast_uint32_int32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint32)
    test_type = mstype.int32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
8 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint32 to data_type int64
'''

def test_cast_uint32_int64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint32)
    test_type = mstype.int64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
9 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint32 to data_type float16
'''

def test_cast_uint32_float16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint32)
    test_type = mstype.float16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
10 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint32 to data_type float32
'''

def test_cast_uint32_float32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint32)
    test_type = mstype.float32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
11 TEST_SUMMARY:test operator cast with input shape (2, 4), and data_type uint32 to data_type float64
'''

def test_cast_uint32_float64_2d():
    input_x = Tensor(np.random.randn(2, 4), mstype.uint32)
    test_type = mstype.float64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
12 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint32 to data_type bool
'''

def test_cast_uint32_bool_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint32)
    test_type = mstype.bool_
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
Unit4 Test Type uint64
'''

'''
1 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint64 to data_type uint8
'''

def test_cast_uint64_uint8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint64)
    test_type = mstype.uint8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
2 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint64 to data_type uint16
'''

def test_cast_uint64_uint16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint64)
    test_type = mstype.uint16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
3 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint64 to data_type uint32
'''

def test_cast_uint64_uint32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint64)
    test_type = mstype.uint32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
5 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint64 to data_type int8
'''

def test_cast_uint64_int8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint64)
    test_type = mstype.int8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
6 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint64 to data_type int16
'''

def test_cast_uint64_int16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint64)
    test_type = mstype.int16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
7 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint64 to data_type int32
'''

def test_cast_uint64_int32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint64)
    test_type = mstype.int32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
8 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint64 to data_type int64
'''

def test_cast_uint64_int64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint64)
    test_type = mstype.int64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
9 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint64 to data_type float16
'''

def test_cast_uint64_float16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint64)
    test_type = mstype.float16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
10 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint64 to data_type float32
'''

def test_cast_uint64_float32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint64)
    test_type = mstype.float32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
11 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint64 to data_type float64
'''

def test_cast_uint64_float64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint64)
    test_type = mstype.float64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
12 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type uint64 to data_type bool
'''

def test_cast_uint64_bool_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.uint64)
    test_type = mstype.bool_
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
Unit1 Test Type int8
'''

'''
1 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int8 to data_type uint8
'''

def test_cast_int8_uint8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int8)
    test_type = mstype.uint8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
2 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int8 to data_type uint16
'''

def test_cast_int8_uint16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int8)
    test_type = mstype.uint16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
3 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int8 to data_type uint32
'''

def test_cast_int8_uint32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int8)
    test_type = mstype.uint32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
5 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int8 to data_type uint64
'''

def test_cast_int8_uint64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int8)
    test_type = mstype.uint64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
7 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int8 to data_type int16
'''

def test_cast_int8_int16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int8)
    test_type = mstype.int16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
8 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int8 to data_type int32
'''

def test_cast_int8_int32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int8)
    test_type = mstype.int32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
9 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int8 to data_type int64
'''

def test_cast_int8_int64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int8)
    test_type = mstype.int64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
10 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int8 to data_type float16
'''

def test_cast_int8_float16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int8)
    test_type = mstype.float16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
11 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int8 to data_type float32
'''

def test_cast_int8_float32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int8)
    test_type = mstype.float32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
12 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int8 to data_type float64
'''

def test_cast_int8_float64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int8)
    test_type = mstype.float64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
13 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int8 to data_type bool
'''

def test_cast_int8_bool_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int8)
    test_type = mstype.bool_
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()


'''
Unit2 Test Type int16
'''

'''
1 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int16 to data_type uint8
'''

def test_cast_int16_uint8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int16)
    test_type = mstype.uint8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
2 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int16 to data_type uint16
'''

def test_cast_int16_uint16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int16)
    test_type = mstype.uint16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
3 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int16 to data_type uint32
'''

def test_cast_int16_uint32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int16)
    test_type = mstype.uint32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
5 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int16 to data_type uint64
'''

def test_cast_int16_uint64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int16)
    test_type = mstype.uint64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
6 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int16 to data_type int8
'''

def test_cast_int16_int8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int16)
    test_type = mstype.int8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
8 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int16 to data_type int32
'''

def test_cast_int16_int32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int16)
    test_type = mstype.int32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
9 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int16 to data_type int64
'''

def test_cast_int16_int64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int16)
    test_type = mstype.int64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
10 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int16 to data_type float16
'''

def test_cast_int16_float16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int16)
    test_type = mstype.float16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
11 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int16 to data_type float32
'''

def test_cast_int16_float32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int16)
    test_type = mstype.float32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
12 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int16 to data_type float64
'''

def test_cast_int16_float64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int16)
    test_type = mstype.float64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
13 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int16 to data_type bool
'''

def test_cast_int16_bool_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int16)
    test_type = mstype.bool_
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()


'''
Unit3 Test Type int32
'''

'''
1 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int32 to data_type uint8
'''

def test_cast_int32_uint8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int32)
    test_type = mstype.uint8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
2 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int32 to data_type uint16
'''

def test_cast_int32_uint16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int32)
    test_type = mstype.uint16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
3 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int32 to data_type uint32
'''

def test_cast_int32_uint32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int32)
    test_type = mstype.uint32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
5 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int32 to data_type uint64
'''

def test_cast_int32_uint64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int32)
    test_type = mstype.uint64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
6 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int32 to data_type int8
'''

def test_cast_int32_int8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int32)
    test_type = mstype.int8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
7 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int32 to data_type int16
'''

def test_cast_int32_int16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int32)
    test_type = mstype.int16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
9 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int32 to data_type int64
'''

def test_cast_int32_int64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int32)
    test_type = mstype.int64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
10 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int32 to data_type float16
'''

def test_cast_int32_float16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int32)
    test_type = mstype.float16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
11 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int32 to data_type float32
'''

def test_cast_int32_float32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int32)
    test_type = mstype.float32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
12 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int32 to data_type float64
'''

def test_cast_int32_float64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int32)
    test_type = mstype.float64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
13 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int32 to data_type bool
'''

def test_cast_int32_bool_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int32)
    test_type = mstype.bool_
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
Unit4 Test Type int64
'''

'''
1 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int64 to data_type uint8
'''

def test_cast_int64_uint8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int64)
    test_type = mstype.uint8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
2 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int64 to data_type uint16
'''

def test_cast_int64_uint16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int64)
    test_type = mstype.uint16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
3 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int64 to data_type uint32
'''

def test_cast_int64_uint32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int64)
    test_type = mstype.uint32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
5 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int64 to data_type uint64
'''

def test_cast_int64_uint64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int64)
    test_type = mstype.uint64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
6 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int64 to data_type int8
'''

def test_cast_int64_int8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int64)
    test_type = mstype.int8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
7 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int64 to data_type int16
'''

def test_cast_int64_int16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int64)
    test_type = mstype.int16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
8 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int64 to data_type int32
'''

def test_cast_int64_int32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int64)
    test_type = mstype.int32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
10 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int64 to data_type float16
'''

def test_cast_int64_float16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int64)
    test_type = mstype.float16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
11 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int64 to data_type float32
'''

def test_cast_int64_float32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int64)
    test_type = mstype.float32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
12 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int64 to data_type float64
'''

def test_cast_int64_float64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int64)
    test_type = mstype.float64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
13 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type int64 to data_type bool
'''

def test_cast_int64_bool_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.int64)
    test_type = mstype.bool_
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
Unit1 Test Type float16
'''

'''
1 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float16 to data_type uint8
'''

def test_cast_float16_uint8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float16)
    test_type = mstype.uint8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
2 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float16 to data_type uint16
'''

def test_cast_float16_uint16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float16)
    test_type = mstype.uint16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
3 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float16 to data_type uint32
'''

def test_cast_float16_uint32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float16)
    test_type = mstype.uint32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
4 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float16 to data_type uint64
'''

def test_cast_float16_uint64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float16)
    test_type = mstype.uint64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
5 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float16 to data_type int8
'''

def test_cast_float16_int8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float16)
    test_type = mstype.int8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
6 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float16 to data_type int16
'''

def test_cast_float16_int16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float16)
    test_type = mstype.int16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
7 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float16 to data_type int32
'''

def test_cast_float16_int32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float16)
    test_type = mstype.int32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
8 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float16 to data_type int64
'''

def test_cast_float16_int64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float16)
    test_type = mstype.int64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
9 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float16 to data_type float32
'''

def test_cast_float16_float32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float16)
    test_type = mstype.float32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
10 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float16 to data_type float64
'''

def test_cast_float16_float64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float16)
    test_type = mstype.float64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
11 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float16 to data_type bool
'''

def test_cast_float16_bool_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float16)
    test_type = mstype.bool_
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
Unit2 Test Type float
'''

'''
1 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float to data_type uint8
'''

def test_cast_float32_uint8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float32)
    test_type = mstype.uint8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
2 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float32 to data_type uint16
'''

def test_cast_float32_uint16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float32)
    test_type = mstype.uint16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
3 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float32 to data_type uint32
'''

def test_cast_float32_uint32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float32)
    test_type = mstype.uint32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
4 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float32 to data_type uint64
'''

def test_cast_float32_uint64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float32)
    test_type = mstype.uint64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
5 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float32 to data_type int8
'''

def test_cast_float32_int8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float32)
    test_type = mstype.int8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
6 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float32 to data_type int32
'''

def test_cast_float32_int32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float32)
    test_type = mstype.int32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
7 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float32 to data_type int64
'''

def test_cast_float32_int64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float32)
    test_type = mstype.int64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
8 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float32 to data_type float16
'''

def test_cast_float32_float16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float32)
    test_type = mstype.float16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
9 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float32 to data_type float64
'''

def test_cast_float32_float64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float32)
    test_type = mstype.float64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
10 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float32 to data_type bool
'''

def test_cast_float32_bool_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float32)
    test_type = mstype.bool_
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()



'''
Unit3 Test Type float64
'''

'''
1 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float64 to data_type uint8
'''

def test_cast_float64_uint8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float64)
    test_type = mstype.uint8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
2 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float64 to data_type uint16
'''

def test_cast_float64_uint16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float64)
    test_type = mstype.uint16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
3 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float64 to data_type uint32
'''

def test_cast_float64_uint32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float64)
    test_type = mstype.uint32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
4 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float64 to data_type uint64
'''

def test_cast_float64_uint64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float64)
    test_type = mstype.uint64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
5 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float64 to data_type int8
'''

def test_cast_float64_int8_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float64)
    test_type = mstype.int8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
6 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float64 to data_type int16
'''

def test_cast_float64_int16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float64)
    test_type = mstype.int16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
7 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float64 to data_type int32
'''

def test_cast_float64_int32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float64)
    test_type = mstype.int32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
8 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float64 to data_type int64
'''

def test_cast_float64_int64_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float64)
    test_type = mstype.int64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
9 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float64 to data_type float16
'''

def test_cast_float64_float16_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float64)
    test_type = mstype.float16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
10 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float64 to data_type float32
'''

def test_cast_float64_float32_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float64)
    test_type = mstype.float32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
11 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type float64 to data_type bool
'''

def test_cast_float64_bool_3d():
    input_x = Tensor(np.random.randn(2, 4, 8), mstype.float64)
    test_type = mstype.bool_
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
Unit1 Test Type bool
'''

'''
1 TEST_SUMMARY:test operator cast with input shape (2), and data_type bool to data_type uint8
'''

def test_cast_bool_uint8():
    input_x = Tensor(np.random.randint(2), mstype.bool_)
    test_type = mstype.uint8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
2 TEST_SUMMARY:test operator cast with input shape (2), and data_type bool to data_type uint16
'''

def test_cast_bool_uint16():
    input_x = Tensor(np.random.randint(2), mstype.bool_)
    test_type = mstype.uint16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
3 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type bool to data_type uint32
'''

def test_cast_bool_uint32():
    input_x = Tensor(np.random.randint(2), mstype.bool_)
    test_type = mstype.uint32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
4 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type bool to data_type uint64
'''

def test_cast_bool_uint64():
    input_x = Tensor(np.random.randint(2), mstype.bool_)
    test_type = mstype.uint64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
5 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type bool to data_type int8
'''

def test_cast_bool_int8():
    input_x = Tensor(np.random.randint(2), mstype.bool_)
    test_type = mstype.int8
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
6 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type bool to data_type int16
'''

def test_cast_bool_int16():
    input_x = Tensor(np.random.randint(2), mstype.bool_)
    test_type = mstype.int16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
7 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type bool to data_type int32
'''

def test_cast_bool_int32():
    input_x = Tensor(np.random.randint(2), mstype.bool_)
    test_type = mstype.int32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
8 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type bool to data_type int64
'''

def test_cast_bool_int64():
    input_x = Tensor(np.random.randint(2), mstype.bool_)
    test_type = mstype.int64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
9 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type bool to data_type float16
'''
'''
some problem
'''

def test_cast_bool_float16():
    input_x = Tensor(np.random.randint(2), mstype.bool_)
    test_type = mstype.float16
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
10 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type bool to data_type float32
'''

def test_cast_bool_float32():
    input_x = Tensor(np.random.randint(2), mstype.bool_)
    test_type = mstype.float32
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()

'''
11 TEST_SUMMARY:test operator cast with input shape (2, 4, 8), and data_type bool to data_type float64
'''

def test_cast_bool_float64():
    input_x = Tensor(np.random.randint(2), mstype.bool_)
    test_type = mstype.float64
    fact = CastMock(inputs=[input_x, test_type])
    fact.forward_cmp()
