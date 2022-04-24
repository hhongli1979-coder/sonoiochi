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


