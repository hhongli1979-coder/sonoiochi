from ..share.ops.primitive.truncatednormal_ops import TruncatedNormalFactory
from ..share.ops.primitive.truncatednormal_ops import TruncatedNormal
import numpy as np
from ..share.utils import allclose_nparray
from mindspore import Tensor
from mindspore.common.dtype import pytype_to_dtype
import pytest

'''
TEST_SUMMARY:inuput_shape_2d, seed=1
'''


def test_truncatednormal_input_shape_2d():
    fact = TruncatedNormalFactory(input_shape=[2, 3], seed=1)
    out1 = fact.forward_mindspore_impl()
    out2 = fact.forward_mindspore_impl()
    allclose_nparray(out1, out2, fact.loss, fact.loss)


