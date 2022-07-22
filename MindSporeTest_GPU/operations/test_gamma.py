from ..share.ops.primitive.gamma_ops import GammaFactory
from ..share.utils import allclose_nparray
import numpy as np
from mindspore import Tensor
import mindspore.ops.composite as C
from mindspore.common import dtype as mstype
from mindspore.common import set_seed
import pytest

'''
TEST_SUMMARY:test operator gamma with input_shape=(5,), alpha=(5,), beta=(5,), seed=9.
'''


def test_gamma_input_1d_a_1d_b_1d():
    fact = GammaFactory(input_shape=(5,), alpha=(5,), beta=(5,), seed=9)
    fact.forward_cmp()


