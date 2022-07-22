from ..share.ops.primitive.reduceany_ops import ReduceAnyFactory
from ..share import AnyNetFactory
from ..share.ops.primitive.reduceall_ops import ReduceAll
import numpy as np
import pytest

'''
TEST_SUMMARY:Reducesany算子正向测试，input_shape=(2, 2), axis = 1, keep_dims = False, dtype=bool
'''


def test_reduceany_input_2x2():
    input_shape = (2, 2)
    axis = 1
    keep_dims = False
    fact = ReduceAnyFactory(input_shape, axis, keep_dims)
    fact.forward_cmp()


