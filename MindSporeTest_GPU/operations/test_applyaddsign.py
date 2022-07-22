from ..share.ops.primitive.applyaddsign_ops import ApplyAddSignFactory
import numpy as np
import pytest

'''
TEST_SUMMARY: test operator ApplyAddSign, input_shape=(3, 3)
'''


def test_forward_applyaddsign_input_shape_3x3():
    fact = ApplyAddSignFactory(var_shape=(3, 3), m_shape=(3, 3), lr=0.001, alpha=1.0,
                               sign_decay=0.99, beta=0.9, grad=(3, 3), dtype=np.float32)
    fact.forward_cmp()


