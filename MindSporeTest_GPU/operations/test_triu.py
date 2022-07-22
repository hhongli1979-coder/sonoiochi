from ..share import AnyNetFactory
from ..share.ops.nn.triu_ops import TriuFactory
from ..share.ops.nn.triu_ops import Triu
import numpy as np
import pytest

'''
TEST_SUMMARY:test operator triu with input_shape=(512,), input_k=0, dtype=np.float16
'''


def test_triu_input_shape_512_input_k_0():
    fact = TriuFactory(input_shape=(512,), input_k=0, dtype=np.float16)
    fact.forward_cmp()


