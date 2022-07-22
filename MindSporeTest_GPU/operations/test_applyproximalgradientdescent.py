import numpy as np
from ..share.ops.primitive.applyproximalgradientdescent_ops import \
    ApplyProximalGradientDescentFactory
import pytest

'''
TEST_SUMMARY:test operator applyproximalgradientdescent with var_shape=(2, 3),delta_shape=(2, 3),
delta dtype is float32
'''


def test_applyproximalgradientdescent_forward_2x3_fp32():
    fact = ApplyProximalGradientDescentFactory(var_shape=(2, 3), delta_shape=(2, 3), alpha=0.01,
                                               l1=0.0, l2=0.0,
                                               dtype=np.float32)
    fact.forward_cmp()


