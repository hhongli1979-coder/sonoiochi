from ..share.ops.primitive.besseli1e_ops import Besseli1eFactory
from ..share import AnyNetFactory
from ..share.ops.primitive.besseli1e_ops import Besseli1e
import numpy as np
import pytest

'''
TEST_SUMMARY:besseli1e算子正反向测试, input_shape=(64, 64), dtype=fp32
'''


def test_besseli1e_input_64x64():
    fact = Besseli1eFactory(input_shape=(64, 64))
    fact.forward_cmp()
    fact.grad_cmp()


