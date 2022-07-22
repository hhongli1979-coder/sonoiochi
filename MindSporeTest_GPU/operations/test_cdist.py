from mindspore import Tensor
from mindspore.common import dtype as mstype
import numpy as np
import pytest
from ..share import AnyNetFactory
from ..share.ops.primitive.cdist_ops import Cdist
from ..share.ops.primitive import CdistMock

'''
TEST_SUMMARY: test cdist with input_x shape (10, 33, 28), input_y shape (10, 48, 28),
type mstype.float32, p use default value: 2.0
'''


def test_cdist_p_default():
    input_x = Tensor(np.random.randn(10, 33, 28), dtype=mstype.float32)
    input_y = Tensor(np.random.randn(10, 48, 28), dtype=mstype.float32)
    fact = CdistMock(inputs=[input_x, input_y])
    fact.forward_cmp()
    fact.grad_cmp()


