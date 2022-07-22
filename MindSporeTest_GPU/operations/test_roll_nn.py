from mindspore import Tensor
from mindspore.common import dtype as mstype
import numpy as np
import pytest
from ..share import AnyNetFactory
from ..share.ops.nn.roll_ops import Roll
from ..share.ops.nn import RollMock

'''
TEST_SUMMARY: test roll with input shape (3, 3, 3, 3), axis in range of [-4, 4)
              shift = [1, 1, 1, 1, 1, 1, 1, 1]
              axis = [-4, -3, -2, -1, 0, 1, 2, 3]
              dtype = float32
'''


def test_roll_axis_in_range():
    input_x = Tensor(np.random.randn(3, 3, 3, 3), dtype=mstype.float32)
    fact = RollMock(attributes={'shift': [1, 1, 1, 1, 1, 1, 1, 1],
                                'axis': [-4, -3, -2, -1, 0, 1, 2, 3]}, inputs=[input_x])
    fact.forward_cmp()
    fact.grad_cmp()


