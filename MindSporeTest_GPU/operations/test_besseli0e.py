from ..share.ops.primitive.besseli0e_ops import Besseli0eFactory
from ..share import AnyNetFactory
from ..share.ops.primitive.besseli0e_ops import Besseli0e
import numpy as np
import pytest

'''
TEST_SUMMARY:besseli0e算子正反向测试, input_shape=(64, 64), dtype=fp32
'''


def test_besseli0e_input_64x64():
    fact = Besseli0eFactory(input_shape=(64, 64))
    fact.forward_cmp()
    fact.grad_cmp()


