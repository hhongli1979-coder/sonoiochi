from ..share.ops.primitive.cosh_ops import CoshFactory
from ..share import AnyNetFactory
import numpy as np
from ..share.ops.primitive.cosh_ops import Cosh
import pytest

'''
TEST_SUMMARY:cosh算子正反向测试，inputa_shape=(1, ), data_type float16
'''


def test_cosh_forward_input_1():
    fact = CoshFactory(input_shape=(1,), dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


