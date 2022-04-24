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


