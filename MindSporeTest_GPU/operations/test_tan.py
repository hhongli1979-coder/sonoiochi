from ..share.ops.primitive.tan_ops import TanFactory
import numpy as np
import pytest


'''
TEST_SUMMARY:Tan算子正反向测试,input_shape=(2, 3)
'''


def test_tan_input_2x3():
    fact = TanFactory(input_shape=(2, 3))
    fact.forward_cmp()
    fact.grad_cmp()


