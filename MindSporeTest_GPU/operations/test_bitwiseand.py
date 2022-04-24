from ..share.utils import allclose_nparray
from ..share import AnyNetFactory
from ..share.ops.primitive.bitwiseand_ops import BitwiseAnd
from ..share.ops.primitive.bitwiseand_ops import BitwiseAndFactory
from mindspore import Tensor
import numpy as np
import pytest

'''
TEST_SUMMARY:bitwiseand with input_shape_x1 = (2,3),input_shape_x2 = (2,3)
'''


def test_bitwiseand_input_2d():
    input_shape_x1 = (2, 3)
    input_shape_x2 = (2, 3)
    fact = BitwiseAndFactory(input_shape_x1, input_shape_x2, dtype1=np.int16, dtype2=np.int16)
    fact.forward_cmp()


