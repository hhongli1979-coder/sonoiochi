from ..share.ops.primitive.assignsub_ops import AssignSubFactory
import numpy as np
from mindspore import Tensor
import pytest

'''
TEST_SUMMARY:AssignSub基本测试用例
'''


def test_assignsub_input_6():
    input_shape = (6,)
    fact = AssignSubFactory(input_shape=input_shape, dtype=np.uint8)
    fact.forward_cmp()


