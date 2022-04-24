from ..share.ops.nn.range_ops import RangeFactory
from mindspore import Tensor
import pytest

'''
TEST_SUMMARY:range算子正向测试，start=1, limit=5, delta=2
'''


def test_range_input_int():
    fact = RangeFactory(start=1, limit=5, delta=2)
    fact.forward_cmp()
    fact.grad_cmp()


