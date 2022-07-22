from ..share.ops.primitive.poisson_ops import PoissonFactory
from ..share.utils import allclose_nparray
from mindspore import Tensor
import numpy as np
import mindspore.ops.composite as C
from mindspore.common import dtype as mstype
from mindspore.common import set_seed
import pytest

'''
TEST_SUMMARY:test operator poisson with input_shape=(128,),
mean_shape =(128,), should be support broadcast
'''


def test_poisson_input_1d_mean_shape_1():
    fact = PoissonFactory(input_shape=(128,), mean_shape=(128,))
    fact.forward_cmp()


