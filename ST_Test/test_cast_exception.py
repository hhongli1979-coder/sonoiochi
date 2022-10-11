import numpy as np
import pytest
from mindspore.common import dtype as mstype
from mindspore.common.tensor import Tensor
from ..share import AnyNetFactory
from ..share.ops.primitive.cast_ops import CastMock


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
