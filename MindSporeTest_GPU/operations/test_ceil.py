from ..share.ops.primitive.ceil_ops import CeilFactory
from ..share import AnyNetFactory
import numpy as np
from ..share.ops.primitive.ceil_ops import Ceil
import pytest

'''
TEST_SUMMARY:Test operator acosh with input shape (1, ), data_type float16
'''


def test_ceil_input_shape_1_dtype_float16():
    input_shape = (1,)
    fact = CeilFactory(input_shape, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


