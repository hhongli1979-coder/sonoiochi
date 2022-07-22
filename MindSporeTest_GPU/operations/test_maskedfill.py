from mindspore import Tensor
from mindspore.common import dtype as mstype
import numpy as np
import pytest
from ..share import AnyNetFactory
from ..share.ops.primitive.maskedfill_ops import MaskedFill
from ..share.ops.primitive import MaskedFillMock

'''
TEST_SUMMARY: test maskedfill with the shape of 'input' and 'mask' is 2d, and the dtype is float16.
'''


def test_maskedfill_input_2d_float16():
    input_list = []
    input_list.append(Tensor(np.random.randn(10, 12), dtype=mstype.float16))
    input_list.append(
        Tensor(np.random.choice(a=[False, True], size=(10, 12), p=[0.5, 0.5]), dtype=mstype.bool_))
    input_list.append(Tensor(np.random.randn(), dtype=mstype.float16))
    fact = MaskedFillMock(inputs=input_list)
    fact.forward_cmp()
    fact.grad_cmp()


