from ..share import AnyNetFactory
from ..share.ops.primitive.atanh_ops import AtanhFactory
import numpy as np
import pytest
from ..share.ops.primitive.atanh_ops import Atanh
from mindspore import Tensor

'''
TEST_SUMMARY:atanh input_shape=(1024, ), dtype=fp32
'''


def test_atanh_input_1024_fp32():
    fact = AtanhFactory(intput_x_shape=(1024,))
    fact.forward_cmp()
    fact.grad_cmp()


