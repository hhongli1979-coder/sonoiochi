from ..share.ops.primitive.approximateequal_ops import ApproximateEqualFactory
from ..share import AnyNetFactory
from ..share.ops.primitive.approximateequal_ops import ApproximateEqual
import numpy as np
import pytest

'''
TEST_SUMMARY:ApproximateEqual算子正向测试，input_shape=(1,)
'''


def test_approximateequal_input_1():
    fact = ApproximateEqualFactory(input_shape=(1,))
    fact.forward_cmp()


