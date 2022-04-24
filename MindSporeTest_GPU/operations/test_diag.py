from ..share.ops.primitive.diag_ops import DiagFactory
from ..share import AnyNetFactory
from ..share.ops.primitive.diag_ops import Diag
import numpy as np
import pytest

'''
TEST_SUMMARY:Diag算子正向测试，input_shape=(3, 3), dtype=fp32
'''


def test_diag_input_3x3():
    input_shape = (3, 3)
    fact = DiagFactory(input_shape)
    fact.forward_cmp()
    fact.grad_cmp()


