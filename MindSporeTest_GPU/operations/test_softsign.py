from ..share.ops.primitive.softsign_ops import SoftsignFactory
from ..share import AnyNetFactory
from ..share.ops.primitive.softsign_ops import Softsign
import numpy as np
import pytest

'''
TEST_SUMMARY: test operator Softsign, input_x_shape=(2, 2), dtype=fp32
'''


def test_softsign_input_2x2():
    input_x_shape = (2, 2)
    fact = SoftsignFactory(input_x_shape, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


