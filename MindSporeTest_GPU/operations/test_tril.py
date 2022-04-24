from ..share import AnyNetFactory
from ..share.ops.nn.tril_ops import TrilFactory
from ..share.ops.nn.tril_ops import Tril
import numpy as np
import pytest

'''
TEST_SUMMARY:test operator tril with input_shape=(512,), input_k=0, dtype=np.float16
'''


def test_tril_input_shape_512_input_k_0():
    fact = TrilFactory(input_shape=(512,), input_k=0, dtype=np.float16)
    fact.forward_cmp()


