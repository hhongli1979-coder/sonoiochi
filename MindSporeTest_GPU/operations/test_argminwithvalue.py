from ..share.ops.primitive.argminwithvalue_ops import ArgMinWithValueFactory
import numpy as np
from mindspore.ops import operations as P
import pytest


'''
TEST_SUMMARY:ArgMinWithValue算子正反向测试,input_shape=[256, 2000], axis=0, keep_dims=False
'''


def test_argmin_with_value_input_256x2000_axis_0_keep_false():
    fact = ArgMinWithValueFactory(input_shape=[256, 2000], axis=0, keep_dims=False)
    fact.forward_cmp()
    fact.grad_cmp()


